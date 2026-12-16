"""Synthetic tests for calibration on contiguous training histories."""
import json
import unittest

import numpy as np

from portswitch_sr import coupled, rotation


def network(h=.04, sign=1):
    """Complementary port pairs driven by a rotating, balanced source."""
    N = np.vstack((np.eye(2), -np.eye(2))) / np.sqrt(2)
    model = coupled.compile_model(dict(
        G=[.2, .5, 1.], B=[0., .3, -.8], N=N, Q=np.eye(2),
        bias=[.5]*4, dt=.005, frequency=5., plane=np.eye(2),
        J=sign*np.array([[0., -1.], [1., 0.]]), h=h, R=.1))
    return model


def trajectory(model, h, rows, phase=0.):
    """Generate both switched half steps and unchanged trapezoidal steps."""
    G, B = np.array(model["G"]), np.array(model["B"])
    T = np.array(model["T"])
    R = model["R"]
    angle = np.arctan2(model["s"], model["c"])

    def source(k):
        return np.array([np.cos(phase+angle*k), np.sin(phase+angle*k)])

    q = np.array([.1, -.4])
    v, i, paths = [], [], []
    for k in range(rows+1):
        code = (k//3) % 3
        m = h*(R+1/G[code])
        if k % 3 == 0:
            for shift in (-.5, 0.):
                q = (q-h*source(k+shift))/(1+m)
        else:
            q = ((1-m)*q-h*(source(k-1)+source(k)))/(1+m)
        voltage = .5-T @ q/G[code]
        v.append(voltage)
        i.append(G[code]*voltage+B[code]*.01)
        paths.append([code]*4)
    state = np.array(paths[1:])
    history = dict(v=np.array(v[1:]), i=np.array(i[1:]),
                   v2=np.array(v[:-1]), i2=np.array(i[:-1]),
                   dc=np.ones((rows, 1)), dc2=np.ones((rows, 1)), vf=np.full((rows, 1), .01),
                   g=np.zeros_like(state), gp=np.zeros_like(state))
    return history, state


class RotationTests(unittest.TestCase):
    def test_both_biases_and_rotation_directions(self):
        for sign in (1, -1):
            for factor in (.999, 1.001):
                with self.subTest(sign=sign, factor=factor):
                    model = network(.04*factor, sign)
                    history, previous = trajectory(model, .04, 127)
                    original = json.dumps(model)
                    got, audit = rotation.recalibrate(model, history, previous, ["a"]*127)
                    self.assertAlmostEqual(got["h"], .04, places=12)
                    self.assertEqual(json.dumps(model), original)
                    self.assertIsNot(got["blocks"], model["blocks"])
                    self.assertEqual(dict(got, h=model["h"]), model)
                    self.assertEqual(audit["window_length"], 40)
                    self.assertEqual(audit["window_count"], 3)
                    self.assertEqual(audit["groups"][0]["discarded_tail"], 7)
                    self.assertLess(audit["source_rmse_after"]["median"], 1e-12)
                    self.assertLess(audit["source_rmse_after"]["median"],
                                    audit["source_rmse_before"]["median"])
                    json.dumps(audit, allow_nan=False)

    def test_unequal_group_lengths_do_not_weight_the_final_median(self):
        model = network()
        histories, states, ids = [], [], []
        for j, (h, size) in enumerate(((.041, 327), (.039, 40), (.04, 81))):
            a, state = trajectory(model, h, size, phase=j*.25)
            histories.append(a)
            states.append(state)
            ids.extend([j]*size)
        data = {k: np.vstack([a[k] for a in histories]) for k in histories[0]}
        updated, audit = rotation.recalibrate(model, data, np.vstack(states), ids)
        self.assertEqual(audit["window_count"], 11)
        self.assertAlmostEqual(updated["h"], .04, places=12)
        self.assertAlmostEqual(audit["window_h"]["median"], .041, places=12)
        self.assertAlmostEqual(audit["group_medians"]["mad"], .001, places=12)

    def test_jacobian_by_finite_difference(self):
        model = network()
        history, previous = trajectory(model, .04, 80)
        data = rotation._prepare(model, history, previous, [0]*80)
        h = np.array([.039, .041])
        _, jac = rotation._residual(data, h)
        eps = 1e-6
        plus, _ = rotation._residual(data, h*np.exp(eps))
        minus, _ = rotation._residual(data, h*np.exp(-eps))
        np.testing.assert_allclose(jac, (plus-minus)/(2*eps), atol=1e-8, rtol=1e-7)

    def test_group_and_lag_boundaries(self):
        model = network()
        history, previous = trajectory(model, .04, 80)
        for ids in ([0]*79, [0]*39+[1]*41, [0, 1]*40, [0]*79+[np.nan]):
            with self.assertRaises(ValueError):
                rotation.recalibrate(model, history, previous, ids)
        wrong = previous.copy()
        wrong[0] = (wrong[0]+1) % 3
        with self.assertRaises(ValueError):
            rotation.recalibrate(model, history, wrong, [1]*80)
        for key in ("v2", "i2", "dc2"):
            data = dict(history)
            data[key] = history[key].copy()
            data[key][1, 0] += .05
            with self.assertRaises(ValueError):
                rotation.recalibrate(model, data, previous, [1]*80)

    def test_invalid_model_and_unidentified_source_fail_closed(self):
        model = network()
        a, state = trajectory(model, .04, 80)
        for bad in ({}, dict(model, h=-1.), dict(model, h=np.nan),
                    dict(model, blocks=[]), dict(model, c=.01), dict(model, R=-1.)):
            with self.assertRaises(ValueError):
                rotation.recalibrate(bad, a, state, [1]*80)
        no_motion = {k: np.zeros_like(v) for k, v in a.items()}
        with self.assertRaises(ValueError):
            rotation.recalibrate(model, no_motion, np.zeros_like(state), [1]*80)

    def test_no_current_command_dependency(self):
        model = network()
        a, state = trajectory(model, .04, 80)
        baseline = rotation.recalibrate(model, a, state, [1]*80)
        altered = dict(a, g=1-a["g"], gp=1-a["gp"])
        self.assertEqual(baseline, rotation.recalibrate(model, altered, state, [1]*80))
