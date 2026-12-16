"""Synthetic checks for the optional two-current-mode reduction."""
import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr import coupled


def synthetic(rng, rows=31):
    """Four independent voltage coordinates with unequal support sizes."""
    basis = np.zeros((7, 4))
    for j, ids in enumerate(([3], [2, 5, 1], [0, 6], [4])):
        vec = rng.normal(size=len(ids))
        basis[list(ids), j] = vec / np.linalg.norm(vec)
    mix = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    N = basis @ mix
    Q = np.linalg.qr(rng.normal(size=(4, 2)))[0]
    parameters = dict(
        G=np.array([.01, .3, .6]), B=np.array([.001, .27, -.48]),
        N=N, Q=Q, bias=rng.uniform(.25, .8, len(N)), dt=2e-4, frequency=30.,
        plane=np.eye(2), J=np.array([[0., 1.], [-1., 0.]]), h=.017, R=.2)
    shape = (rows, len(N))
    history = {key: rng.normal(size=shape) for key in ("v", "i", "v2", "i2")}
    history.update({key: rng.integers(2, size=shape) for key in ("g", "gp")})
    history.update({key: rng.uniform(.01, .8, (rows, 1)) for key in ("dc", "dc2", "vf")})
    previous = rng.integers(3, size=shape)
    older = rng.integers(3, size=shape)
    older[::2] = previous[::2]
    return parameters, history, previous, older


def dense_oracle(c, a, previous, older):
    """Direct constrained solves, independent of the scalar compiler."""
    N, Q, G, B, h, R = (c[k] for k in ("N", "Q", "G", "B", "h", "R"))
    T = N @ Q
    I = np.eye(T.shape[1])
    angle = 2*np.pi*c["frequency"]*c["dt"]

    def rotate(fraction):
        angle_f = angle*fraction
        return I*np.cos(angle_f) + c["J"]*np.sin(angle_f)

    bounds = (B[0] - B[1:]) / (G[1:] - G[0])
    stages = [[], []]
    output = []
    for k, old in enumerate(previous):
        bus = c["bias"]*a["dc"][k, 0]
        bus2 = c["bias"]*a["dc2"][k, 0]
        vf = a["vf"][k, 0]
        q = -T.T @ a["i"][k]
        q2 = -T.T @ a["i2"][k]
        z = T.T @ (a["v"][k]-bus)
        z2 = T.T @ (a["v2"][k]-bus2)
        K = N.T @ np.diag(G[old]) @ N
        M = Q.T @ np.linalg.solve(K, Q) + R*I
        if np.any(old != older[k]):
            A, b = I+h*M+rotate(-.5), (2*I+h*M) @ (z-R*q)
        else:
            A, b = I+rotate(-1), z+z2-R*(q+q2)
        e = np.linalg.solve(A, b-(q-q2)/h)
        gate = a["g"][k]
        state = np.where(gate == a["gp"][k], old, 2*gate)
        for stage in stages:
            K = N.T @ np.diag(G[state]) @ N
            gain = np.linalg.solve(K, Q)
            offset = np.linalg.solve(K, N.T @ (G[state]*bus+B[state]*vf))
            C = I+h*(Q.T @ gain+R*I)
            current = q
            for shift in (.5, 1.):
                current = np.linalg.solve(C, current-h*(Q.T @ offset+rotate(shift) @ e))
            volts = bus - N @ (offset+gain @ current)
            stage.append(volts)
            state = np.where(volts < bounds[0]*vf, 1,
                             np.where((volts > bounds[1]*vf) & (gate == 1), 2, 0))
        output.append(state)
    return np.array(output), np.array(stages)


class CoupledTests(unittest.TestCase):
    def setUp(self):
        self.params, self.a, self.p, self.older = synthetic(np.random.default_rng(175))
        self.model = coupled.compile_model(self.params)

    def test_scalar_voltage_matches_dense_oracle_in_both_rotation_directions(self):
        for sign in (1., -1.):
            params = dict(self.params, J=sign*self.params["J"])
            model = json.loads(json.dumps(coupled.compile_model(params), allow_nan=False))
            self.assertEqual(sorted(len(b["ids"]) for b in model["blocks"]), [1, 1, 2, 3])
            W = np.array([b["w"] for b in model["blocks"]])
            constraints = np.array(model["current_constraints"])
            self.assertEqual(constraints.shape, (4, 2))
            np.testing.assert_allclose(constraints.T @ W, 0., atol=1e-14)
            expected, reference = dense_oracle(params, self.a, self.p, self.older)
            with patch("numpy.linalg.solve", side_effect=AssertionError), \
                    patch("numpy.linalg.inv", side_effect=AssertionError):
                got, volts = coupled.predict(model, self.a, self.p, self.older, trace=True)
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_allclose(volts, reference, atol=1e-11, rtol=1e-11)

    def test_reordering_ports_preserves_outputs(self):
        order = np.random.default_rng(81).permutation(self.p.shape[1])
        params = dict(self.params, N=self.params["N"][order], bias=self.params["bias"][order])
        alternate = coupled.compile_model(params)
        a = {k: v[:, order] if v.shape[1] > 1 else v for k, v in self.a.items()}
        expected = coupled.predict(self.model, self.a, self.p, self.older)
        got = coupled.predict(alternate, a, self.p[:, order], self.older[:, order])
        np.testing.assert_array_equal(got, expected[:, order])

    def test_two_lag_feedback_matches_online_kernel(self):
        step = coupled.make_step(self.model)
        p, older = self.p[0].tolist(), self.older[0].tolist()
        got = []
        for j in range(len(self.p)):
            signals = [self.a[key][j].tolist() for key in ("g", "gp", "v", "i", "v2", "i2")]
            scales = [float(self.a[key][j, 0]) for key in ("dc", "dc2", "vf")]
            next_state = step(*signals, *scales, p, older)
            got.append(next_state)
            older, p = p, next_state
        expected = coupled.feedback(self.model, self.a, self.p[0], self.older[0])
        np.testing.assert_array_equal(got, expected)
        one_row = {k: v[:1] for k, v in self.a.items()}
        np.testing.assert_array_equal(coupled.feedback(self.model, one_row, self.p[0], self.older[0]),
                                      expected[:1])
        with self.assertRaises(RuntimeError):
            coupled.feedback(self.model, self.a, self.p[0], self.older[0], max_passes=0)
        with self.assertRaises(ValueError):
            step(*signals, *scales, [-1]*len(p), older)

    def test_older_reconstruction(self):
        G, B = self.params["G"], self.params["B"]
        history = dict(self.a, i2=G[self.older]*self.a["v2"]+B[self.older]*self.a["vf"])
        np.testing.assert_array_equal(coupled.reconstruct_older(self.model, history), self.older)

    def test_invalid_support_rank_rotation_and_dynamics(self):
        dense = np.linalg.qr(np.random.default_rng(75).normal(size=self.params["N"].shape))[0]
        cases = (dict(N=dense), dict(Q=self.params["Q"][:, :1]), dict(J=np.eye(2)),
                 dict(G=[.5, .4, .6]), dict(h=0), dict(dt=-1), dict(B=[0., -.1, -.1]),
                 dict(frequency=np.inf))
        for change in cases:
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                coupled.compile_model(dict(self.params, **change))

    def test_malformed_histories_and_states_fail(self):
        for change in (dict(g=self.a["g"]+2), dict(vf=-self.a["vf"]),
                       dict(v=self.a["v"][:, :-1]), dict(dc=self.a["dc"]*np.nan)):
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                coupled.predict(self.model, dict(self.a, **change), self.p, self.older)
        with self.assertRaises(ValueError):
            coupled.predict(self.model, self.a, self.p-3, self.older)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy fitting dependency")
    def test_calibration_on_synthetic_two_mode_network(self):
        # Each voltage coordinate has a complementary pair with a shared DC bus.
        # A rotating source and two backward-Euler half steps generate the histories.
        N = np.vstack((np.eye(2), -np.eye(2))) / np.sqrt(2)
        G, B = np.array([.2, .5, 1.]), np.array([0., .3, -.8])
        dt, h, R, frequency, vf = .001, .05, .1, 3., .01
        q = np.array([.1, -.4])
        v, i, state = [], [], []
        for k in range(1001):
            path = k % 3
            for shift in (-.5, 0.):
                phase = 2*np.pi*frequency*(k+shift)*dt
                source = np.array([np.cos(phase), np.sin(phase)])
                q = (q-h*source)/(1+h*(R+1/G[path]))
            voltage = .5-N @ q/G[path]
            v.append(voltage)
            i.append(G[path]*voltage+B[path]*vf)
            state.append([path]*4)
        p = np.asarray(state[1:])
        a = dict(v=np.array(v[1:]), i=np.array(i[1:]), v2=np.array(v[:-1]), i2=np.array(i[:-1]),
                 dc=np.ones((len(p), 1)), dc2=np.ones((len(p), 1)), vf=np.full((len(p), 1), vf),
                 g=np.zeros_like(p), gp=np.zeros_like(p))
        time = (np.arange(len(p))+2)*dt
        model, audit = coupled.fit(a, p, time, np.zeros(len(p)))
        self.assertEqual(audit["current_rank"], 2)
        self.assertAlmostEqual(model["h"], h, places=6)
        self.assertAlmostEqual(model["R"], R, places=6)
        np.testing.assert_allclose(model["bounds"], [-1., 1.], atol=1e-11)
        with self.assertRaises(ValueError):
            coupled.fit(a, p, time[::-1], np.zeros(len(p)))
        with self.assertRaises(ValueError):
            coupled.fit(a, np.zeros_like(p), time, np.zeros(len(p)))
