import unittest

import numpy as np

from portswitch_sr.path_response import _veto
from portswitch_sr.physics import evaluate
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config


class PathResponseTests(unittest.TestCase):
    def setUp(self):
        n = 160
        rng = np.random.default_rng(321)
        x, dx, r, h = rng.uniform(.1, 1, (4, n))
        gate = np.arange(n) % 2 == 0
        self.env = dict(G1=gate, G1_prev=~gate, G2=np.zeros(n), G3=np.ones(n),
                        vfvd=np.zeros(n), io_prev=x, io_prev2=x-dx, rail=r, other=h,
                        vce1_prev=-np.ones(n), vce2_prev=np.zeros(n))
        self.env['vce2_prev'][1::2] = (2*x+.1*dx+r+.2*h)[::2]
        self.target = np.zeros((n, 5), dtype=bool)
        self.target[::2, 0] = True
        self.target[::6, 1] = True
        x[::6] = 2  # ON samples outside the supported OFF range.
        self.fit = np.arange(n) < 100
        self.valid = ~self.fit
        self.group = self.valid.astype(int)

    def proposal(self, mode='maximum'):
        return _veto(self.env, self.target, self.group, self.fit, self.valid,
                     (1, 2, 3, 4, 5, 'rail', 'other'), 'io_prev', 1e-6, 4, mode)

    def test_calibrate_and_abstain(self):
        for mode in ('maximum', 'guarded'):
            add, veto, audit = self.proposal(mode)
            self.assertEqual(add, 0)
            self.assertEqual(audit['fit_pairs'], 33)
            self.assertEqual(audit['check_pairs'], 20)
            np.testing.assert_allclose(audit['coefficients'], [2, .1, 1, .2])
            hits = evaluate(veto, self.env) > .5
            self.assertFalse((hits & self.target[:, 1]).any())
            self.assertTrue(hits.any())
            # Inference must not inspect either response or path labels.
            inputs = {k: v for k, v in self.env.items() if not k.startswith('vce')}
            np.testing.assert_array_equal(evaluate(veto, inputs) > .5, hits)

    def test_split_and_direction_checks(self):
        self.group[:] = np.arange(len(self.group))
        self.assertIsNone(self.proposal())
        self.group[:] = 0
        self.env['vce1_prev'][self.valid] = 1
        self.assertIsNone(self.proposal())

    def test_non_reverse_on_event_invalidates_entire_rule(self):
        _, veto, _ = self.proposal()
        row = np.flatnonzero(self.valid & (evaluate(veto, self.env) > .5))[0]
        self.env['vce1_prev'][row+1] = 1
        self.target[row, 1] = True
        self.assertIsNone(self.proposal())

    def test_rank_and_missing_support(self):
        self.env['other'] = self.env['rail'].copy()
        self.assertIsNone(self.proposal())
        self.setUp()
        self.target[:, 1] = False
        self.assertIsNone(self.proposal())

    def test_modes_fail_before_training(self):
        for settings in (dict(x_path_response=True), dict(x_open_mode='delta'),
                         dict(x_open_mode='other', x_open_path=True)):
            with self.assertRaises(ValueError):
                fit(None, **settings)
            with self.assertRaises(ValueError):
                _validate_config(None, settings)
