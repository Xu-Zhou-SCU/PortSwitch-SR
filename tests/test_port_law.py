import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from portswitch_sr.mirror import mirror
from portswitch_sr.port_balance import _geometry, attach, checked, observe, prior_signs
from portswitch_sr.port_boundary import _distance, calibrate
from portswitch_sr.port_edge import METHODS, _offset, calibrate as fit_edge
from portswitch_sr.port_resolution import (METHODS as OBSERVERS, _device, uncertainty,
                                          attach as attach_observer)
from portswitch_sr.physics import Trace
from portswitch_sr.port_law import (_memory, _partition, _resize, _switch_loss,
                                    predict, search, step)
from portswitch_sr.port_law_c import _tables, export


def fixture():
    """Independent two-branch circuit with a first-order external load."""
    v, i, state, current = [], [], [], []
    t = np.arange(161)
    rails = np.column_stack([1+.05*np.sin(t), 1+.04*np.cos(t)])
    gates = np.tile([[1, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 0]], (27, 1))[:len(t)]
    previous = 0.
    for (P, N), (g1, g2) in zip(rails, gates):
        for a in ([1.] if g1 else [.001, 1.]):
            for b in ([1.] if g2 else [.001, 1.]):
                u = (a*P-b*N-.8*previous)/(a+b+.1)
                x, y = P-u, N+u
                if ((a == 1.) == bool(g1 or x < 0) and (b == 1.) == bool(g2 or y < 0)):
                    v.append([x, y])
                    i.append([a*x, b*y])
                    state.append([1 if x < 0 else 2*g1, 1 if y < 0 else 2*g2])
                    current.append(a*x-b*y)
        previous = current[-1]
    names = ('G1 G2 G1_prev G2_prev Udcp1_prev Udcn1_prev vce1_prev vce2_prev '
             'ice1_prev ice2_prev io_prev s1_prev s2_prev vfvd').split()
    data = np.column_stack((gates[1:], gates[:-1], rails[:-1], v[:-1], i[:-1],
                            current[:-1], state[:-1], np.zeros(len(t)-1)))
    sym = [dict(channels=[2, 1], reverse=['io'], ports=dict(Udcp1='Udcn1', Udcn1='Udcp1'))]
    return Trace(data, names, np.array(state[1:]), ['S1', 'S2'], np.zeros(len(data)), t[1:]*1e-5), sym


def internal_port():
    """Synthetic split supply with two internal drops differing by U."""
    t = np.arange(96)
    supply = np.column_stack([1.+.2*np.cos(t), 1.-.1*np.cos(t)])
    u = .3*np.sin(t+.1)
    v = np.column_stack([supply[:, 0]-u, supply[:, 1]+u, u*.5, -u*.5])
    names = ('G1 G2 G3 G4 G1_prev G2_prev G3_prev G4_prev Udcp1_prev Udcn1_prev '
             'vce1_prev vce2_prev vce3_prev vce4_prev ice1_prev ice2_prev ice3_prev '
             'ice4_prev io_prev s1_prev s2_prev s3_prev s4_prev vfvd').split()
    spec = [dict(channels=[2, 1, 4, 3], reverse=['io'], ports=dict(Udcp1='Udcn1', Udcn1='Udcp1'))]
    gates = np.ones((len(t), 4))
    gates[:, 0] = (t % 3 != 0)
    last = np.roll(gates, 1, axis=0)
    x = np.column_stack([gates, last, supply, v, v*.02, u*.04, last, np.full(len(t), .001)])
    channels = ['S1', 'S2', 'S3', 'S4']
    data = Trace(x, names, (2*gates).astype(np.int8), channels, np.zeros(len(t)), t*1e-5)
    n, _ = np.linalg.qr([[-1., 0.], [1., 0.], [0., 1.], [-1., 1.]])
    net = dict(N=n.tolist(), H=np.eye(2, 4).tolist(), w=(n[2]-n[3]).tolist(),
               alpha=[0., 0.], path=[0])
    m = dict(schema='port-law-v2', names=names, channels=channels, symmetries=spec,
             step=1e-5, network=net, slopes=[[.001, 1., 1.]]*4, passive=[False]*4,
             law=[.1, .8, .01, -.05, .001], scale=1., signal=.5, correction=None)
    return data, spec, attach(m)


class PortLaw(unittest.TestCase):
    def test_local_innovation_scales(self):
        ri = np.array([1., 2., 3., 4.])
        ru = np.array([.25, .5, 1., 2.])
        law = np.array([2., -3., .5, -1., -.25])
        prefix = uncertainty(ri, ru, law)
        for name in ('local', 'deferred'):
            np.testing.assert_array_equal(prefix, uncertainty(ri, ru, law, name))
        np.testing.assert_array_equal(uncertainty(ri, ru, law, 'instant'), ri+2*ru)
        rss = uncertainty(ri, ru, law, 'rms')
        self.assertAlmostEqual(rss[2], np.linalg.norm([3., 2., 6., .25, 1., .0625]))
        for name in OBSERVERS:
            np.testing.assert_array_equal(uncertainty(ri, ru, law, name)[:3],
                                          uncertainty(ri[:3], ru[:3], law, name))

    def test_current_error_returns_to_zero_after_isolated_disagreement(self):
        from portswitch_sr.port_resolution import resolve
        data, spec, base = internal_port()
        model = fit_edge(calibrate(base, data, 'joint'), data, 'guard')
        branch = np.ones((3, 4))
        samples = (np.ones((3, 2)), branch, np.array([1., 1.125, 1.]),
                   np.ones(3), np.zeros_like(branch), np.array([1, 0, 3, 2]),
                   branch, np.ones(3), np.full(3, .05), np.zeros(3), np.zeros(3))
        for name in ('instant', 'local', 'rms', 'deferred', 'reciprocal'):
            m = attach_observer(model, name)
            scale = resolve(m, *samples)[-1]
            self.assertEqual(scale[0], 0.)
            self.assertAlmostEqual(scale[1], .0625)
            self.assertEqual(scale[2] > 0., name in ('deferred', 'reciprocal'))

    def test_compiled_scale_uses_gate_history(self):
        data, spec, base = internal_port()
        model = fit_edge(calibrate(base, data, 'joint'), data, 'guard')
        instant = export(attach_observer(model, 'instant'))
        self.assertNotIn('ctx->rh', instant)
        self.assertNotIn('old_i', instant)
        for name in ('local', 'deferred', 'rms'):
            code = export(attach_observer(model, name))
            self.assertIn('if (!held)', code)
            self.assertIn('ctx->rh', code)
            self.assertIn('last!=t.gate', code)

    def test_limited_projection_is_odd_and_bounded(self):
        from portswitch_sr.port_resolution import ROBUST, _limited
        d = np.linspace(-3., 3., 101)
        h = np.linspace(0., 1., 101)
        for mode in ROBUST:
            y = _limited(mode, d, h)
            np.testing.assert_array_equal(y, -_limited(mode, -d, h))
            self.assertTrue((abs(y) <= h/3. + 1.e-15).all())
            self.assertTrue((y*d >= 0.).all())
        with self.assertRaises(ValueError):
            _limited('other', d, h)

    def test_limited_projection_ties_and_outliers(self):
        from portswitch_sr.port_resolution import _limited
        d = np.array([0., 1., .5, 1., 2.])
        h = np.array([0., 0., 1., 1., 1.])
        with np.errstate(all='raise'):
            for mode, expected in [
                    ('bracket', [0., 0., 1./6., 0., 0.]),
                    ('winsor', [0., 0., 1./6., 1./3., 1./3.]),
                    ('biweight', [0., 0., .75**2/6., 0., 0.]),
                    ('cauchy', [0., 0., 2./15., 1./6., 2./15.])]:
                np.testing.assert_allclose(_limited(mode, d, h), expected)

    def test_limited_projection_uses_independent_measurement(self):
        from portswitch_sr.port_resolution import ROBUST, _limited, resolve
        data, spec, base = internal_port()
        model = fit_edge(calibrate(base, data, 'joint'), data, 'guard')
        branch = np.ones((3, 4))
        current = np.array([1.125, 1., .125])
        other = np.array([1., 1., -.0625])
        args = (np.ones((3, 2)), np.zeros_like(branch), current, np.zeros(3),
                np.zeros_like(branch), np.array([1, 0, 3, 2]), branch, other,
                np.full(3, .1), np.zeros(3), np.zeros(3))
        center = .5*(current+other)
        for name in ROBUST:
            observed = resolve(attach_observer(model, name), *args)
            expected = center+_limited(name, -center, .5*abs(current-other))
            np.testing.assert_allclose(observed[0], expected)
            self.assertFalse(isinstance(observed[-1], tuple))

    def test_transport_requires_three_consecutive_observations(self):
        from portswitch_sr.port_resolution import uncertainty
        # Opposite errors must change the result when they cancel through the lag.
        law = np.array([.5, 2., -.25, -.5, .75])
        scale = np.full(7, 5.)
        di = np.array([1., 2., 4., 8., 1., 2., 4.])
        du = np.array([3., 2., 1., 0., 3., 2., 1.])
        active = np.array([True, True, True, False, True, True, True])
        parts = (scale, di, du, active)
        bound = uncertainty(scale, scale, law)
        expected = bound.copy()
        expected[[2, 6]] = abs((4.-.5)-(2.*2.-.25*2.-.5*1.+.75*3.))
        for mode in ('transport', 'hybrid'):
            np.testing.assert_allclose(uncertainty(parts, scale, law, mode), expected)
            opposite = (scale, -di, -du, active)
            np.testing.assert_allclose(uncertainty(opposite, scale, law, mode), expected)
            short = tuple(v[:2] for v in parts)
            np.testing.assert_allclose(uncertainty(short, scale[:2], law, mode), bound[:2])

    def test_joint_measurement_estimators(self):
        from portswitch_sr.port_resolution import resolve
        data, spec, base = internal_port()
        model = fit_edge(calibrate(base, data, 'joint'), data, 'guard')
        # Zero branch voltage implies zero projected current. The other
        # two observations have the same sign, so the median is the smaller.
        branch = np.ones((3, 4))
        current = np.full(3, 1.125)
        other = np.ones(3)
        args = (np.ones((3, 2)), np.zeros_like(branch), current, np.zeros(3),
                np.zeros_like(branch), np.array([1, 0, 3, 2]), branch, other,
                np.full(3, .05), np.zeros(3), np.zeros(3))
        for name, expected in [('transport', 1.0625), ('triple', 2.125/3.),
                               ('hybrid', 2.125/3.), ('consensus', 1.)]:
            observed = resolve(attach_observer(model, name), *args)
            np.testing.assert_allclose(observed[0], expected)
            self.assertEqual(isinstance(observed[-1], tuple), name in ('hybrid', 'transport'))

    def test_clean_measurements_keep_reciprocal_path(self):
        from portswitch_sr.port_resolution import JOINT, resolve
        data, spec, base = internal_port()
        model = fit_edge(calibrate(base, data, 'joint'), data, 'guard')
        for name in JOINT:
            x = np.ones(3)
            b = np.ones((3, 4))
            samples = (np.ones((3, 2)), b, x, np.zeros(3), b, np.array([1, 0, 3, 2]),
                       b, x, np.zeros(3), np.zeros(3), np.zeros(3))
            observed = resolve(attach_observer(model, name), *samples)
            np.testing.assert_array_equal(observed[0], x)
            if isinstance(observed[-1], tuple):
                self.assertFalse(observed[-1][-1].any())

    def test_conductance_after_history_projection(self):
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .005])
        i = np.array([0., 1., .076])
        gates = np.ones((3, 2))
        r = np.array([.01, .01, 0.])
        e, du = .010, -.055
        for mode, residual in [('budget_lag', e*(1.-.7*.7/1.1)),
                               ('budget_pair', 0.),
                               ('budget_span', e*.001/(9.9*.008)),
                               ('budget_clip', 0.)]:
            _, g = _memory(i, u, law, 1., 1., gates, r, True, mode)
            self.assertAlmostEqual(g[2], 9.9+residual/du, msg=mode)

    def test_second_lag_respects_its_own_interval(self):
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .005])
        i = np.array([0., 1., .076])
        gates = np.ones((3, 2))
        for radius in (0., .0001, .01):
            r = np.array([radius, .01, 0.])
            _, g = _memory(i, u, law, 1., 1., gates, r, True, 'budget_pair')
            unexplained = .010*(1.-.49/.5)-.1*min(9.9*radius, .010*.1/.5)
            self.assertAlmostEqual(g[2], 9.9-unexplained/.055)

    def test_rail_reflection_and_limits(self):
        from portswitch_sr.port_resolution import RAIL, _rail_update
        ep = np.array([1., 0., -2., -3., 1.])
        en = np.array([-2., 3., -1., 2., 0.])
        r = np.array([0., 1., 2., .5, 1.])
        u = np.array([.25, -.5, 1., -1., 0.])
        for mode in RAIL:
            even, odd = _rail_update(mode, ep, en, r, abs(ep), abs(en), u, r)
            a, b = _rail_update(mode, en, ep, r, abs(en), abs(ep), -u, r)
            np.testing.assert_array_equal(a, even)
            np.testing.assert_array_equal(b, -odd)
            self.assertTrue((abs(odd) <= np.minimum(r, .5*abs(u))).all())

    def test_rail_measurement_cost_and_parity(self):
        from portswitch_sr.port_resolution import _rail_update
        x = np.array([0., 1., 1.])
        p, n = np.array([0., 1., 1.]), np.array([0., 1., -1.])
        for mode in ('rail_joint', 'rail_even', 'rail_odd', 'rail_concord'):
            even, odd = _rail_update(mode, p, n, x, x, x, 2*x, x)
            np.testing.assert_allclose(even, [0., 0. if mode == 'rail_odd' else .5, 0.])
            np.testing.assert_allclose(odd, [0., 0., 0. if mode == 'rail_even' else 2./3.])

    def test_concord_does_not_exceed_weaker_path(self):
        from portswitch_sr.port_resolution import _rail_update
        x = np.ones(4)
        even, odd = _rail_update('rail_concord', 2*x, np.array([.2, -.2, 0., -3.]),
                                 x, x, x, x, x)
        np.testing.assert_allclose(even, [.1, 0., 0., 0.])
        np.testing.assert_allclose(odd, [0., .2*2./3., 0., .5])

    def test_voltage_band_endpoints(self):
        from portswitch_sr.port_resolution import _voltage_band
        radius = np.array([0., 1., 1., 1., 1.])
        shift = np.array([0., -1., -.25, .5, 1.])
        center, width = _voltage_band('band_inner', shift, radius)
        np.testing.assert_array_equal(center, shift)
        np.testing.assert_array_equal(width, [0., 0., .75, .5, 0.])
        self.assertTrue(np.all(abs(center)+width <= radius))
        for mode in ('band_overlap', 'band_dual'):
            center, width = _voltage_band(mode, shift, radius)
            np.testing.assert_array_equal(center-width, np.maximum(-radius, shift-radius))
            np.testing.assert_array_equal(center+width, np.minimum(radius, shift+radius))

    def test_voltage_band_reflection_and_saturation(self):
        from portswitch_sr.port_resolution import BAND, _voltage_band
        shift = np.array([-.5, -.25, 0., .25, .5])
        radius = np.full_like(shift, .5)
        for mode in BAND:
            du, r = _voltage_band(mode, shift, radius)
            opposite, reflected = _voltage_band(mode, -shift, radius)
            np.testing.assert_array_equal(du, -opposite)
            np.testing.assert_array_equal(r, reflected)
            # At the saturated endpoint in the direction of the correction,
            # the endpoint cannot travel farther than the proposed shift.
            self.assertTrue(np.all(abs(du)+r <= radius+abs(shift)))
            if mode != 'band_move':
                np.testing.assert_array_equal(abs(du)+r, radius)
        np.testing.assert_array_equal(radius, .5)

    def test_gate_symmetry_does_not_imply_conduction(self):
        from portswitch_sr.port_resolution import ORBIT, _orbit_support
        flip = np.array([1, 0, 3, 2])
        gate = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0],
                         [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]])
        v = np.tile([1., -1., 0., 0.], (6, 1))
        branch = v.copy()
        branch[3, 1] = 0.
        branch[4, 1] = 1.
        v[5, 1] = -.25
        off = np.full(4, .125)
        drop = np.full(6, .25)
        for mode in ORBIT:
            res = _orbit_support(mode, flip, gate, v, branch, off, drop, drop, drop)
            expected = [1, 0, 0, 1, 1, 1] if mode == 'orbit_fixed' else [1, 0, 0, 0, 0, 0]
            np.testing.assert_array_equal(res, expected)
            reflected = _orbit_support(mode, flip, gate[:, flip], v[:, flip],
                                       branch[:, flip], off[flip], drop, drop, drop)
            np.testing.assert_array_equal(reflected, res)

    def test_orbit_interval_excludes_a_knee_in_either_branch(self):
        from portswitch_sr.port_resolution import _orbit_support
        v = np.array([[1., -1.], [.75, -1.], [1., -1.], [1., -1.]])
        branch = np.array([[1., -1.], [1., -1.], [.25, -1.], [1., -.25]])
        args = (np.array([1, 0]), np.ones_like(v), v, branch, np.full(2, .25),
                np.full(4, .5), np.full(4, .25), np.full(4, .5))
        np.testing.assert_array_equal(_orbit_support('orbit_clear', *args), [1, 0, 0, 0])
        np.testing.assert_array_equal(_orbit_support('orbit_flow', *args), [1]*4)

    def test_common_displacement_requires_agreement_and_respects_polarity(self):
        from portswitch_sr.port_resolution import DUAL, _common_displacement
        a = np.array([3., -2., 0., 1., 1., 4.])
        b = np.array([4., 1., 1., 2., 1., 3.])
        u = np.array([8., 8., 8., 0., -1., 4.])
        r, i, half = np.full_like(u, 2.), u/2., abs(u)
        for mode in DUAL:
            du, di = _common_displacement(mode, a, b, r, u, i, half)
            mu, mi = _common_displacement(mode, -b, -a, r, -u, -i, half)
            np.testing.assert_array_equal(mu, -du)
            np.testing.assert_array_equal(mi, -di)
            edge = 0. if mode == 'dual_gate' else 2.
            np.testing.assert_array_equal(du, [edge, 0., 0., 0., .5, edge])

    def test_dual_current_and_voltage_share_a_safe_fraction(self):
        from portswitch_sr.port_resolution import _common_displacement
        u = np.array([4., -4., 4., 0., 2.])
        i = np.array([8., 8., 0., 1., 1.e-300])
        half = np.array([.25, .5, .5, .5, 1.e30])
        a = np.ones_like(u)
        du, di = _common_displacement('dual_state', a, a, a, u, i, half)
        np.testing.assert_array_equal(du, [.125, .25, 0., 0., 1.])
        np.testing.assert_array_equal(di, [.25, -.5, 0., 0., .5e-300])
        np.testing.assert_array_equal(i*du, u*di)
        self.assertTrue((abs(di) <= half).all())

    def test_paired_measurements_preserve_branch_and_signed_zero(self):
        from portswitch_sr.port_resolution import PAIRED, _paired_measurements
        table = np.array([[.25, 2., 4.]]*4)
        passive = np.zeros(4, dtype=bool)
        v = np.array([[2., -2., 2., -0.]])
        i = np.array([[4., -1., -1., 0.]])
        f, eps = np.array([0.]), np.array([.1])
        for mode in PAIRED:
            z, a = _paired_measurements(mode, table, passive, v, i, f, np.ones_like(v), eps, eps)
            self.assertAlmostEqual(z[0, 0], 1.5 if mode == 'pair_mean' else 1.2)
            self.assertEqual(z[0, 2], 2.)
            self.assertTrue(np.signbit(z[0, 3]))
            if mode in ('pair_kcl', 'pair_clip'):
                self.assertAlmostEqual(a[0, 0], 4.*z[0, 0])
                self.assertAlmostEqual(a[0, 1], 2.*z[0, 1])
            else:
                np.testing.assert_array_equal(a, i)

    def test_paired_measurements_passive_and_permutation(self):
        from portswitch_sr.port_resolution import PAIRED, _paired_measurements
        table = np.array([[.1, 3., 0.], [.1, 3., 4.]])
        passive = np.array([True, False])
        v = np.array([[-.4, .5], [-.1, -.2]])
        i = np.array([[-.6, 1.], [.02, -.2]])
        f = np.full(2, .1)
        rho, eta = np.array([.03, .02]), np.array([.02, .04])
        for mode in PAIRED:
            args = (mode, table, passive, v, i, f, np.array([[0., 1.]]*2), rho, eta)
            z, a = _paired_measurements(*args)
            rv, ri = _paired_measurements(mode, table[::-1], passive[::-1], v[:, ::-1],
                                          i[:, ::-1], f, np.array([[1., 0.]]*2), rho, eta)
            np.testing.assert_array_equal(rv[:, ::-1], z)
            np.testing.assert_array_equal(ri[:, ::-1], a)
            self.assertTrue(-.4 < z[0, 0] < -.3)
            if mode in ('pair_kcl', 'pair_clip'):
                self.assertAlmostEqual(a[0, 0], 3.*(z[0, 0]+.1))

    def test_confidence_from_contraction(self):
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .1])
        gates = np.ones((3, 2))
        # G*r1 = 2T, half of the radius is removed. Innovation after clipping is T/2.
        t = .001
        r = np.array([0., 2*t/9.9, t/9.9])
        i = np.array([0., 1., 1.016+10*r[2]+t/2])
        for mode, w in [('trust_linear', .25), ('trust_square', .25),
                        ('trust_ratio', .2), ('trust_joint', .25)]:
            h, g = _memory(i, u, law, 1., 1., gates, r, True, mode)
            gain = 1/.6 if mode == 'trust_joint' else .7/1.1
            shift = t/4*((1.-w)/.7+w*gain)
            self.assertAlmostEqual(g[2], 9.9)
            self.assertAlmostEqual(h[2], .7*(i[2]-9.9*(.1+r[2]))+.1*(.1+r[2])-.1*(.01+shift))

    def test_confidence_full_and_unresolved(self):
        from portswitch_sr.port_resolution import TRUST
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .1])
        i = np.array([0., 1., 1.026])
        gates = np.ones((3, 2))
        for radius in ([0., .01, 0.], [0., .01, .01], [0., .00001, 0.]):
            args = i, u, law, 1., 1., gates, np.array(radius), True
            for mode in TRUST:
                ref = 'lag_joint' if mode == 'trust_joint' else 'lag_center'
                if radius[2] or radius[1] < .001:
                    ref = 'reciprocal'
                expected = np.array(_memory(*args, ref))
                if ref == 'lag_center' and mode != 'trust_square':
                    # Only the capped weight reaches unity at a finite signal.
                    e = 9.9*radius[1]-.001
                    w = e/(e+.001) if mode == 'trust_linear' else e*e/(e*e+1.e-6)
                    base = np.array(_memory(*args, 'reciprocal'))
                    expected = base+w*(expected-base)
                np.testing.assert_allclose(_memory(*args, mode), expected, atol=1.e-14)

    def test_shunt_lag_gains(self):
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .1])
        i = np.array([0., 1., 1.026])
        r = np.array([0., .01, 0.])
        gates = np.ones((3, 2))
        for mode, gain in [('lag_equal', 1/.6), ('lag_center', .7/1.1),
                           ('lag_budget', 1/.7), ('lag_joint', 1/.6)]:
            h, g = _memory(i, u, law, 1., 1., gates, r, True, mode)
            self.assertAlmostEqual(g[2], 9.9)
            self.assertAlmostEqual(h[2], .7*.036+.01-.1*(.01+.01*gain))

    def test_shunt_debit_and_interval(self):
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .005])
        i = np.array([0., 1., .076])
        gates = np.ones((3, 2))
        r = np.array([0., .01, 0.])
        _, before = _memory(i, u, law, 1., 1., gates, r, True)
        self.assertNotAlmostEqual(before[2], before[1])
        for mode in ('lag_budget', 'lag_joint'):
            _, g = _memory(i, u, law, 1., 1., gates, r, True, mode)
            self.assertAlmostEqual(g[2], g[1])
        # The two-step interval alone can obscure the voltage difference.
        r = np.array([1., 0., 0.])
        _, g = _memory(i, u, law, 1., 1., gates, r, True, 'lag_joint')
        self.assertEqual(g[2], g[1])

    def test_shunt_lag_mirror_causal_and_resolved(self):
        from portswitch_sr.port_resolution import LAG
        law = np.array([.1, .7, .1, -.1, 0.])
        gates = np.ones((5, 2))
        u = np.array([0., .1, .09, .1, .11])
        i = np.array([0., 1., 1.15, 1.06, 1.12])
        r = np.array([0., .01, .002, 0., 0.])
        small = r*1.e-10
        ref = _memory(i, u, law, 1., 1., gates, small, True)
        for mode in LAG:
            np.testing.assert_array_equal(_memory(i, u, law, 1., 1., gates, small, True, mode), ref)
            h, g = _memory(i, u, law, 1., 1., gates, r, True, mode)
            for k in range(1, len(u)+1):
                rev, rg = _memory(-i[:k], -u[:k], law, 1., 1., gates[:k], r[:k], True, mode)
                np.testing.assert_array_equal(rev, -h[:k])
                np.testing.assert_array_equal(rg, g[:k])

    def test_shunt_resolved_signal_keeps_old_memory(self):
        from portswitch_sr.port_resolution import SHUNT
        law = np.array([.1, .7, .1, -.1, 0.])
        u = np.array([0., .1, .09, .12, .05, .01])
        i = np.array([0., 1., .95, 1.21, .51, .12])
        gates = np.ones((len(i), 2))
        r = np.full(len(i), 1.e-10)
        before = _memory(i, u, law, 1., 1., gates, r, True)
        self.assertTrue(before[1][1] > 0.)
        for mode in SHUNT:
            np.testing.assert_array_equal(_memory(i, u, law, 1., 1., gates, r, True, mode), before)

    def test_shunt_projection_uses_measured_current(self):
        law = np.array([.1, .7, .1, -.1, 0.])
        gates = np.ones((3, 2))
        u = np.array([0., .1, .09])
        i = np.array([0., 1., 1.15])
        radius = np.full(3, .01)
        before, g = _memory(i, u, law, 1., 1., gates, radius, True)
        h, new = _memory(i, u, law, 1., 1., gates, radius, True, 'project')
        self.assertEqual(new[2], g[1])
        v = (i[2]-h[1])/(new[1]+law[0])
        expected = .7*(i[2]-new[1]*v)+.1*v-.1*(i[1]-new[1]*u[1])
        self.assertAlmostEqual(h[2], expected)
        self.assertNotAlmostEqual(h[2], before[2])

    def test_shunt_observer_mirror_prefix_and_peak(self):
        from portswitch_sr.port_resolution import SHUNT
        law = np.array([.1, .7, .1, -.1, 0.])
        gates = np.ones((5, 2))
        u = np.array([0., .1, .09, .1, .11])
        i = np.array([0., 1., 1.15, 1.06, 1.12])
        radius = np.array([0., 0., .01, 0., 0.])
        results = {}
        for mode in SHUNT:
            h, g = _memory(i, u, law, 1., 1., gates, radius, True, mode)
            results[mode] = h
            for k in range(1, len(u)+1):
                rev, rg = _memory(-i[:k], -u[:k], law, 1., 1., gates[:k], radius[:k], True, mode)
                np.testing.assert_array_equal(rev, -h[:k])
                np.testing.assert_array_equal(rg, g[:k])
        self.assertNotEqual(results['project'][3], results['envelope'][3])
        self.assertNotEqual(results['damp'][2], results['variance'][2])

    def test_displacement_checks_guard_and_mirror(self):
        from examples.port_displacement import displacements, margins
        from examples.port_pressure import measurements
        data, spec, base = internal_port()
        model = attach_observer(fit_edge(calibrate(base, data, 'joint'), data, 'guard'), 'biweight')
        original = data.X.tobytes()
        out = dict(displacements(data.X, data.names))
        self.assertEqual(len(out), 30)
        reference = dict(measurements(data.X, data.names))
        for fmt, suffix in [('fp16', '16'), ('sig4', '4')]:
            for field in ('both', 'current', 'voltage'):
                target = reference[fmt if field == 'both' else field+suffix]
                np.testing.assert_array_equal(out[f'{fmt}_{field}_1'], target)
                np.testing.assert_array_equal(out[f'{fmt}_{field}_2'], data.X+(target-data.X)/2)
        records = list(margins(model, data))
        self.assertEqual(len(records), len(out))
        self.assertTrue(all(r['applied'] <= r['radius_ok'] <= r['residual_ok']
                            and r['mirror_differences'] == 0 for r in records))
        self.assertEqual(data.X.tobytes(), original)

    def test_unit_sweep(self):
        from examples.port_pressure import audit, measurements, unit_sweep
        data, spec, base = internal_port()
        model = attach_observer(fit_edge(calibrate(base, data, 'joint'), data, 'guard'), 'instant')
        original = data.X.tobytes()
        before = dict(measurements(data.X, data.names))
        groups = dict(unit_sweep(data.X, data.names))
        self.assertEqual(len(groups), 16)
        for fmt in ('fp16', 'sig4'):
            self.assertEqual(groups[fmt+'_unit0'].tobytes(), before[fmt].tobytes())
        for x in groups.values():
            np.testing.assert_array_equal(x[:, :8], data.X[:, :8])
            np.testing.assert_array_equal(x[:, -5:], data.X[:, -5:])
        result = audit(model, data, sweep=True)['conditions']
        self.assertEqual(len(result), 64)
        self.assertTrue(all(row['x_difference'] == row['s_difference'] == 0 for row in result))
        self.assertEqual(original, data.X.tobytes())

    def test_independent_sensor_audit(self):
        from examples.port_pressure import audit
        data, spec, base = internal_port()
        model = attach_observer(fit_edge(calibrate(base, data, 'joint'), data, 'guard'), 'reciprocal')
        combined = Trace(np.vstack([data.X]*2), data.names, np.vstack([data.y]*2), data.channels,
                         np.repeat([0, 1], len(data.X)), np.tile(data.time, 2))
        rows = audit(model, combined)['conditions']
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({r['precision'] for r in rows}), 10)
        for row in rows:
            self.assertEqual(row['labels'], combined.y.size)
            self.assertEqual(len(row['devices']), 8)
            self.assertEqual(row['x'], sum(v['fp']+v['fn'] for v in row['devices']))
            self.assertEqual(row['s_difference']+row['x_difference'], 0)
        combined.time[len(data.X):] *= 2
        with self.assertRaises(ValueError):
            audit(model, combined)

    def test_branch_law_roundtrip(self):
        vf = np.full(6, .15)
        v = np.array([[-.3, -.3], [-.15, -.15], [-.05, -.05],
                      [.15, .15], [.3, .3], [.3, .3]])
        last = np.array([[1, 0]]*5+[[0, 0]])
        passive = np.array([False, True])
        table = np.array([[.01, 1., 2.], [.01, 1., 0.]])
        current = _device(table, passive, v, vf, last, False)
        self.assertAlmostEqual(current[4, 0], .3015)
        self.assertAlmostEqual(current[5, 0], .003)
        self.assertAlmostEqual(current[1, 1], 0.)
        np.testing.assert_allclose(_device(table, passive, current, vf, last, True), v)

    def test_propagate_two_completed_lags(self):
        ri = np.array([1., 2., 3., 4.])
        ru = np.array([.25, .5, 1., 2.])
        law = np.array([2., -3., .5, -1., -.25])
        z = uncertainty(ri, ru, law)
        self.assertEqual(z[2], 3.+2.+6.+.25+1.+.0625)
        np.testing.assert_array_equal(z[:3], uncertainty(ri[:3], ru[:3], law))

    def test_signed_voltage_underflow_with_current(self):
        v = np.tile([0., -0.], (4, 1))
        gates = np.ones_like(v)
        branch = np.array([[1e-16, -1e-16], [1e-16, -0.], [-1e-16, 1e-16], [0., -0.]])
        args = (v, branch, np.array([1, 0]), gates, gates, np.zeros(4), np.ones(4))
        self.assertEqual(prior_signs(*args).tobytes(), v.tobytes())
        actual = prior_signs(*args, allow_current=True)
        np.testing.assert_array_equal(actual[0], [1., -1.])
        self.assertEqual(actual[1:].tobytes(), v[1:].tobytes())

    def test_resolution_prefix_reversal_and_validation(self):
        data, spec, base = internal_port()
        m = fit_edge(calibrate(base, data, 'joint'), data, 'guard')
        old = export(m)
        original = data.X.tobytes()
        for name in OBSERVERS:
            a = attach_observer(m, name)
            self.assertEqual(a['schema'], 'port-law-v7')
            self.assertNotIn('@', export(a))
            for dt in (5e-6, 1e-5):
                y = predict(a, data.X, dt)
                z = predict(a, mirror(data, spec).X, dt)
                np.testing.assert_array_equal(y[:48], predict(a, data.X[:48], dt))
                np.testing.assert_array_equal(y, z[:, [1, 0, 3, 2]])
        self.assertEqual(original, data.X.tobytes())
        self.assertEqual(old, export(m))
        for bad in (dict(a, resolution='invalid'), dict(a, schema='port-law-v6'),
                    dict(a, slopes=[[0., 1., 1.]]*4), dict(a, edge=dict(a['edge'], method='soft'))):
            with self.assertRaises(ValueError):
                predict(bad, data.X, 1e-5)
            with self.assertRaises(ValueError):
                export(bad)

    def test_edge_residual_causal_and_odd(self):
        i = np.array([0., 2., -2., 2., 2., 2., 2., 2., 3., 2.])
        g = np.zeros_like(i)
        g[6] = 1.
        radius = np.array([0., 1., 2., 3., 0., 0., 0., 0., 0., 0.])
        edge = np.ones(len(i), dtype=bool)
        edge[4] = False
        reverse = np.ones(len(i), dtype=bool)
        reverse[5] = False
        def values(method, n=10, sign=1):
            return _offset(method, 2000., sign*i[:n], i[:n]*0., 1., i[:n]*0.,
                           g[:n], radius[:n], 2.+i[:n]*0., reverse[:n], edge[:n])
        np.testing.assert_array_equal(values('guard'), [0, 2, 0, 0, 0, 0, 0, 0, 0, 2])
        np.testing.assert_array_equal(values('bounded'), [0, 1, 0, 0, 0, 0, 0, 0, 0, 2])
        np.testing.assert_allclose(values('soft')[:4], [0., 4./3., -1., .8])
        np.testing.assert_array_equal(values('edge')[:4], [0., 2., -2., 2.])
        for method in METHODS:
            np.testing.assert_array_equal(values(method), -values(method, sign=-1))
            np.testing.assert_array_equal(values(method)[:6], values(method, 6))

    def test_edge_paired_and_frozen(self):
        data, spec, base = internal_port()
        joint = calibrate(base, data, 'joint')
        old = export(joint)
        for method in METHODS:
            m = fit_edge(joint, data, method)
            self.assertEqual(m['edge'], fit_edge(joint, mirror(data, spec), method)['edge'])
            self.assertEqual(m['edge']['paired_samples'] % 2, 0)
            self.assertEqual(export(m), export(json.loads(json.dumps(m))))
            for dt in (1e-5, 5e-6):
                y = predict(m, data.X, dt)
                z = predict(m, mirror(data, spec).X, dt)
                np.testing.assert_array_equal(y, z[:, [1, 0, 3, 2]])
                np.testing.assert_array_equal(y[:43], predict(m, data.X[:43], dt))
        self.assertEqual(old, export(joint))
        self.assertNotIn('edge', joint)

    def test_edge_reject_inconsistent(self):
        data, spec, base = internal_port()
        joint = calibrate(base, data, 'joint')
        with self.assertRaises(ValueError):
            fit_edge(base, data, 'guard')
        with self.assertRaises(ValueError):
            fit_edge(joint, data, 'unknown')
        m = fit_edge(joint, data, 'guard')
        bad = [dict(m, schema='port-law-v5'), dict(joint, schema='port-law-v6'),
               dict(base, edge=m['edge']), dict(m, boundary=dict(mode='rails', gains=[0, 0]))]
        for extra in (dict(method='other'), dict(gain=2), dict(gain=float('nan')),
                      dict(paired_samples=65), dict(paired_samples=62, gain=1.)):
            bad.append(dict(m, edge=dict(m['edge'], **extra)))
        for model in bad:
            with self.assertRaises(ValueError):
                predict(model, data.X, 1e-5)
            with self.assertRaises(ValueError):
                export(model)

    def test_mixed_radix(self):
        from itertools import product
        for active in ([True], [True, False, True], [True, False, True, True] * 2, [True] * 8):
            n = len(active)
            flip = list(reversed(range(n))) if active == active[::-1] else list(range(n))
            codes, swap = _tables(active, flip)
            self.assertEqual(len(codes), 1 << n)
            for bits in range(1 << n):
                expected = sum(((bits >> j) & 1) << k for j, k in enumerate(flip))
                self.assertEqual(swap[bits], expected)
                self.assertEqual(swap[expected], bits)
            for i, digits in enumerate(product(*(range(3 if g else 2) for g in active))):
                neg = sum((v == 1) << j for j, v in enumerate(digits))
                pos = sum((v == 2) << j for j, v in enumerate(digits))
                self.assertEqual(i, codes[neg] + 2 * codes[pos])

    def test_packed_export(self):
        data, spec = fixture()
        model = search(data, spec)
        self.assertEqual(export(model), export(model, packed=False))
        # Add a fixed passive channel. Odd widths must disable paired loads.
        model['channels'].append('S3')
        model['names'].append('vce3_prev')
        model['symmetries'][0]['channels'].append(3)
        model['passive'].append(True)
        model['slopes'].append([.001, 1., 1.])
        net = model['network']
        net['N'].append([0.] * len(net['w']))
        for row in net['H']:
            row.append(0.)
        src = export(model, packed=True)
        self.assertIn('#if 0 && !defined(PS_FORCE_SCALAR)', src)
        self.assertNotIn('@', src)
        self.assertIn('PS_COUNT=18', src)

    def test_active_distance(self):
        data, spec = fixture()
        m = search(data, spec)
        rhs = np.array([[1., 1., .2, 0.]])
        # Equal unit slopes and b = 0.1 give U = -0.2 / 2.1.
        # The first boundary occurs when |U| reaches 1.
        gate = np.ones((1, 2))
        np.testing.assert_allclose(_distance(m, gate, gate*2, rhs), [1.9])
        with self.assertRaises(ValueError):
            _distance(m, gate*0, gate*2, rhs)

    def test_boundary_mirrors_and_prefix(self):
        data, spec, base = internal_port()
        model = calibrate(base, data, 'joint')
        self.assertNotIn('boundary', base)
        self.assertEqual(model['schema'], 'port-law-v5')
        self.assertEqual(model['boundary'], calibrate(base, mirror(data, spec), 'joint')['boundary'])
        for dt in (1e-5, 5e-6):
            y = predict(model, data.X, dt)
            z = predict(model, mirror(data, spec).X, dt)
            np.testing.assert_array_equal(y, z[:, [1, 0, 3, 2]])
            np.testing.assert_array_equal(y[:53], predict(model, data.X[:53], dt))
        for gains in ([1.], [0., float('nan')], ['a', 'b']):
            bad = dict(model, boundary=dict(mode='joint', gains=gains))
            with self.assertRaises(ValueError):
                export(bad)
            with self.assertRaises(ValueError):
                predict(bad, data.X, 1e-5)
        with self.assertRaises(ValueError):
            calibrate(base, data, 'unknown')

    def test_history_correction_is_causal(self):
        i = np.array([.01, .02, .05, .02, .012])
        u = np.array([.02, .001, .003, .0007, .0004])
        radius = np.array([.001, .01, .01, .0001, .00001])
        last = np.ones((5, 2))
        law = np.array([.1, .8, .01, -.05, .001])
        plain = _memory(i, u, law, 1., .5, last, radius)[0]
        h = _memory(i, u, law, 1., .5, last, radius, smooth=True)[0]
        self.assertTrue(np.any(h != plain))
        for k in (1, 3, 4):
            z = _memory(i[:k], u[:k], law, 1., .5, last[:k], radius[:k], smooth=True)[0]
            np.testing.assert_array_equal(h[:k], z)

    def test_dual_projection_and_prefix(self):
        flip = np.array([1, 0])
        network = dict(N=[[2**-.5], [-2**-.5]], H=np.zeros((2, 2)),
                       w=[2**.5], alpha=[0, 0], path=[0])
        cfg = _geometry(network, flip, 'signed')
        model = dict(network=network, names=['ice1_prev', 'ice2_prev'], balance=cfg)
        v = np.array([[.1, .2], [.05, .05], [90., 70.]])
        rails = np.array([[0., .3], [.04, .05], [0., 40.]])
        x = np.array([[.5, -.5], [0., 0.], [6., 12.]])
        i = np.array([-.4, 0., 3.2])
        result = observe(model, x, rails, v, i, flip)
        np.testing.assert_allclose(result[0], [-.45, 0., 3.1])
        np.testing.assert_allclose(result[1], [-.1, 0., 20.])
        self.assertTrue(np.all(result[2] >= 0))
        reverse = observe(model, x[:, flip], rails[:, flip], v[:, flip], -i, flip)
        prefix = observe(model, x[:2], rails[:2], v[:2], i[:2], flip)
        for j in range(4):
            np.testing.assert_array_equal(prefix[j], result[j][:2])
            expected = [-result[0], -result[1], result[2], x[:, flip]][j]
            np.testing.assert_array_equal(reverse[j], expected)
        cfg['weights'][0][2] = np.nextafter(cfg['weights'][0][2], 1.)
        self.assertEqual(checked(model, flip), cfg)
        cfg['weights'][0][2] += 1
        with self.assertRaises(ValueError):
            observe(model, x, rails, v, i, flip)

    def test_missing_internal_path(self):
        t, spec = fixture()
        model = search(t, spec, relative=True)
        with self.assertRaisesRegex(ValueError, 'internal voltage path'):
            attach(model)
        self.assertNotIn('balance', model)

    def test_signed_zero_needs_both_measurements(self):
        v = np.tile([0., -0.], (8, 1))
        v[1] = 0.
        branch = v.copy()
        branch[2] = 0.
        branch[3, 0] = 1.
        gates = np.ones_like(v)
        gates[4, 1] = 0.
        last = gates.copy()
        last[5, 0] = 0.
        vf, i = np.zeros((2, len(v)))
        vf[6], i[7] = .1, .1
        before = v.tobytes()
        out = prior_signs(v, branch, np.array([1, 0]), gates, last, vf, i)
        np.testing.assert_array_equal(out[0], [1., -1.])
        self.assertEqual(out[1:].tobytes(), v[1:].tobytes())
        self.assertEqual(before, v.tobytes())

    def test_homogeneous_margin(self):
        # A change of scale moves the raw margin across the boundary, but not m/|I-h|.
        t = np.arange(160)
        edge = (t >= 40).astype(float)
        i = np.where(t % 2, -1., 1.) * (1. + (t % 17))
        v = i * .2
        h = i * .75
        low = (t % 3 == 0)
        margin = np.abs(i-h) * np.where(low, .25, 1.)
        slope = np.where(edge == 0, .05, np.where(low, .125, -.25))
        law = np.array([.25, .75, 0., 0., 0.])
        rows = np.column_stack([margin, edge, i, .25*v + h + slope*i, v,
                                i, v, i, v])
        flipped = rows.copy()
        flipped[:, 2:] *= -1
        paired = [rows, flipped]
        corr = _partition(paired, law, 'memory')
        self.assertAlmostEqual(corr['cut'], .625)
        self.assertAlmostEqual(corr['low'], .125)
        self.assertAlmostEqual(corr['high'], -.25)
        self.assertAlmostEqual(corr['held'], .05)
        self.assertLess(_switch_loss(paired, law, corr), 1e-22)
        self.assertGreater(_switch_loss(paired, law, _partition(paired, law, 'voltage')), 1.)
        self.assertIsNone(_partition(paired, np.array([.25, 1., 0., 0., 0.]), 'memory'))
        self.assertIsNone(_partition([rows[:10]], law, 'current'))
        with self.assertRaises(ValueError):
            _partition(paired, law, 'unknown')

    def test_opt_in_margin(self):
        data, spec = fixture()
        original = search(data, spec)
        self.assertEqual(original['schema'], 'port-law-v2')
        self.assertNotIn('mode', original['selection'])
        trial = search(data, spec, relative=True)
        self.assertIn('mode', trial['selection'])
        np.testing.assert_array_equal(predict(trial, data.X, trial['step']), data.y)
        corr = dict(basis='memory', cut=.5, low=.1, high=-.1, held=0.)
        wrong = dict(original, correction=corr)
        with self.assertRaises(ValueError):
            export(wrong)
        with self.assertRaises(ValueError):
            predict(wrong, data.X, trial['step'])
        current = dict(wrong, schema='port-law-v3')
        self.assertIn('ps_corr[1]*fabs(i-h)', export(current))
        self.assertNotIn('@LIMIT@', export(current))
        with self.assertRaises(ValueError):
            export(dict(current, correction=dict(corr, basis='missing')))
        for dt in (1e-5, 5e-6):
            y = predict(current, data.X, dt)
            np.testing.assert_array_equal(y, predict(current, mirror(data, spec).X, dt)[:, ::-1])

    def test_step_and_dc(self):
        self.assertEqual(step([0., 1e-5, 2e-5]), 1e-5)
        for times in (None, [1], [1, 1], [0, 1, 3]):
            with self.assertRaises(ValueError):
                step(times)
        w = np.array([.01, .8, .005, 0., 0.])
        b, a, c, d, e = _resize(w, .5)
        self.assertAlmostEqual((b+c+e)/(1-a-d), .015/.2)
        self.assertAlmostEqual(a*a, .8)

    def test_history(self):
        u = np.array([1., .8, .6, .01, .008, .007])
        i = np.array([.1, .11, .12, .13, .1, .09])
        last = np.zeros((6, 2))
        law = np.array([.1, .4, 0., 0., 0.])
        h, g = _memory(i, u, law, 1., 1., last)
        self.assertGreater(g[3], 0)
        for n in range(1, len(i)+1):
            a, b = _memory(-i[:n], -u[:n], law, 1., 1., last[:n])
            np.testing.assert_allclose(a, -h[:n])
            np.testing.assert_array_equal(b, g[:n])

    def test_paired_fit(self):
        data, spec = fixture()
        model = json.loads(json.dumps(search(data, spec)))
        self.assertEqual(model['paired_rows'], len(data.X)*2)
        p = predict(model, data.X, 1e-5)
        np.testing.assert_array_equal(p, data.y)
        flipped = mirror(data, spec)
        for dt in [1e-5, 5e-6]:
            z = predict(model, data.X, dt)
            np.testing.assert_array_equal(z, predict(model, flipped.X, dt)[:, ::-1])
            h = data.X.copy()
            h[:, -3:-1] = 0.
            np.testing.assert_array_equal(z, predict(model, h, dt))
            np.testing.assert_array_equal(z[:31], predict(model, h[:31], dt))
        with self.assertRaises(ValueError):
            predict(model, data.X, 0)
        with self.assertRaises(ValueError):
            predict(model, data.X[::2], 1e-5)

    def test_port_export(self):
        data, spec = fixture()
        model = search(data, spec)
        source = export(model)
        self.assertEqual(source, export(json.loads(json.dumps(model))))
        self.assertIn('int ps_step(', source)
        self.assertNotIn('malloc(', source)
        with self.assertRaises(ValueError):
            export(dict(model, signal=float("inf")))
        with self.assertRaises(ValueError):
            export(dict(model, network=dict(model['network'], path=[-1])))

    @unittest.skipUnless(shutil.which('gcc'), "GCC required for C99 streaming checks")
    def test_streaming(self):
        data, spec = fixture()
        model = search(data, spec)
        self.check_stream(data, spec, model)
        self.check_stream(data, spec, model, packed=True)
        data, spec, base = internal_port()
        model = calibrate(base, data, 'joint')
        model['boundary']['gains'] = [.01, -.02]
        self.assertEqual(export(model), export(model, packed=True))
        self.check_stream(data, spec, model)
        self.check_stream(data, spec, model, force_scalar=True)
        self.check_stream(data, spec, model, packed=False)
        for method in METHODS:
            candidate = fit_edge(model, data, method)
            self.check_stream(data, spec, candidate)
            self.check_stream(data, spec, candidate, force_scalar=True)
        guard = fit_edge(model, data, 'guard')
        for name in OBSERVERS:
            candidate = attach_observer(guard, name)
            self.check_stream(data, spec, candidate)
            self.check_stream(data, spec, candidate, force_scalar=True)

    def check_stream(self, data, spec, model, packed=None, force_scalar=False):
        # Use a single compiled executable at both intervals and in both directions.
        harness = r"""
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    double row[PS_INPUTS];
    signed char states[PS_N];
    ps_context ctx = {0};
    if (argc != 2 || ps_init(&ctx,0.) != -1) return 2;
    if (ps_init(&ctx,argv[1][0]=='1' ? 1e-5 : 5e-6)) return 3;
    int first=1;
    FILE *inputs=fopen("rows.bin","rb");
    if (!inputs) return 6;
    while (fread(row,sizeof(double),PS_INPUTS,inputs)==PS_INPUTS) {
        ps_context before;
        memcpy(&before,&ctx,sizeof(ctx));
        int idx[]={ps_gate[0],ps_v[1],ps_input[3],ps_last[1]};
        double invalid[]={2.,NAN,INFINITY,-1.};
        for (int j=0;j<4;j++) {
            double save=row[idx[j]];
            row[idx[j]]=invalid[j];
            if (ps_step(&ctx,row,states)!=-1 || memcmp(&before,&ctx,sizeof(ctx))) return 7;
            row[idx[j]]=save;
        }
        if (!first) {
            int i=ps_last[0];
            row[i]=1.-row[i];
            if (ps_step(&ctx,row,states) != -2 || memcmp(&before,&ctx,sizeof(ctx))) return 4;
            row[i]=1.-row[i];
        }
        first=0;
        if (ps_step(&ctx,row,states)) return 5;
        for (int j=0;j<PS_N;j++) printf("%d ", (int)states[j]);
    }
    fclose(inputs);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            header = '#define PS_FORCE_SCALAR 1\n' if force_scalar else ''
            (folder/'cell.c').write_text(header+export(model, packed=packed)+harness, encoding='ascii')
            subprocess.run(['gcc', '-O2', '-std=c99', '-ffp-contract=off',
                            'cell.c', '-lm', '-o', 'cell.exe'], cwd=folder, check=True)
            for dt, flag in [(1e-5, '1'), (5e-6, '2')]:
                for d in [data, mirror(data, spec)]:
                    (folder/'rows.bin').write_bytes(d.X.tobytes())
                    res = subprocess.run([str(folder/'cell.exe'), flag], cwd=folder,
                                         stdout=subprocess.PIPE, check=True)
                    states = np.fromstring(res.stdout.decode('ascii'), dtype=int, sep=' ')
                    np.testing.assert_array_equal(states.reshape(d.y.shape), predict(model, d.X, dt))
