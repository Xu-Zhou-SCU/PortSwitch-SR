"""Check the direction, excitation fit and opt-in standalone mirror route."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from desktop import reproduce
from portswitch_sr.coupled import _phase_columns, _rotation_frame
from portswitch_sr.mirror import validate_phase


class MirrorPhaseTests(unittest.TestCase):
    def test_antiphase_rotation(self):
        h = np.array([1+0j, -1j])
        with self.assertRaisesRegex(ValueError, "unidentified rotation"):
            _rotation_frame([h, -h], False)
        for order in ([h, -h], [-h, h], [1j*h, h, -h]):
            frame = _rotation_frame(order, True)
            rot = np.array([[0., -1.], [1., 0.]])
            np.testing.assert_allclose(frame @ rot @ frame.T, rot, atol=1e-14)

    def test_inconsistent_rotation_rejected(self):
        h = np.array([1+0j, -1j])
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            _rotation_frame([h, h.conj()], True)

    def test_phase_design_preserves_half_step(self):
        t = np.tile(np.linspace(0., 2*np.pi, 21), 2)
        now = np.column_stack((np.cos(t), np.sin(t)))
        half = np.column_stack((np.cos(t-.01), np.sin(t-.01)))
        second = np.arange(len(t)) >= 21
        scale = np.where(second, -1., 1.)[:, None]
        x, y = _phase_columns(now, half, second)
        target = scale * now
        w = np.linalg.lstsq(x, target, rcond=None)[0]
        np.testing.assert_allclose(x @ w, target, atol=1e-13)
        np.testing.assert_allclose(y @ w, scale * half, atol=1e-13)
        with self.assertRaises(ValueError):
            _phase_columns(now, half, second & False)

    def test_mirror_cannot_be_skipped(self):
        for options in [('paired', False, 'four'), ('paired', True, 'off'), ('bad', True, 'four')]:
            with self.assertRaises(ValueError):
                validate_phase(*options)

    def test_export_requires_both_families(self):
        names, outputs = reproduce.layout('VSC')
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)/'train.npz'
            n = 8
            np.savez(data, names=names, channels=outputs, time=np.arange(n)*5e-5,
                     group=np.zeros(n), X=np.zeros((n, len(names))), y=np.zeros((n, len(outputs))))
            def fake(t, **kwargs):
                self.assertTrue(kwargs['mirror_training'])
                self.assertEqual(kwargs['mirror_phase'], 'paired')
                return dict(inputs=names, channels=outputs, rules=[0]*6, search=kwargs), {
                    'mirror_training': dict(total_rows=2*len(t.X))}
            with patch.object(reproduce, 'fit', side_effect=fake):
                out = Path(tmp)/'fresh'
                reproduce.main(['fit', str(data), str(out), '--mirror'])
                plan, model, _ = reproduce.frozen(out)
                self.assertEqual(plan['recipe'], reproduce.MIRROR_RECIPE)
                self.assertTrue(model['search']['mirror_training'])
                self.assertFalse(json.loads((out/'frozen.json').read_bytes())['formal_acceptance'])
