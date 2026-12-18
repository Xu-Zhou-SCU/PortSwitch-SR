"""Synthetic archive, column alignment, and bundled desktop input regressions."""
import importlib.util
import io
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import numpy as np

from portswitch_sr.csvio import prepare
from portswitch_sr.physics import Trace


def one_channel():
    return dict(X=np.array([[1., 0., -0.], [0., 1., 2.], [1., 0., 3.]]),
                names=['G1', 's1_prev', 'ice1_prev'],
                y=np.array([[-1], [0], [1]], dtype=np.int8),
                channels=['S1'], group=['a'] * 3, time=np.arange(3) * 5e-5)


def read(**fields):
    stream = io.BytesIO()
    np.savez(stream, **dict(one_channel(), **fields))
    stream.seek(0)
    return Trace.read(stream)


class TraceInputs(unittest.TestCase):
    def test_signed_states_and_signed_zero(self):
        for dtype in (np.float16, np.float32, np.float64):
            data = read(X=one_channel()['X'].astype(dtype))
            self.assertTrue(np.signbit(data.X[0, 2]))
            np.testing.assert_array_equal(data.y[:, 0], [1, 0, 2])
            self.assertEqual(data.group.tolist(), ['a'] * 3)

    def test_reject_nonreal_and_text_before_conversion(self):
        source = one_channel()
        for key in ('X', 'time', 'y', 'group'):
            values = (np.arange(3.) if key == 'group' else source[key]).astype(complex)
            for imaginary in (0., 2., np.nan):
                values.imag.flat[0] = imaginary
                with self.subTest(key=key, imaginary=imaginary), warnings.catch_warnings():
                    warnings.simplefilter('error')
                    with self.assertRaises(ValueError):
                        read(**{key: values})
        for key in ('X', 'time', 'y'):
            with self.assertRaises(ValueError):
                read(**{key: source[key].astype(str)})

    def test_exact_integer_conversion(self):
        for dtype in (np.int64, np.uint64):
            exact = np.array([0, 2**53, 2**53+2], dtype=dtype)
            data = read(time=exact)
            np.testing.assert_array_equal(data.time.astype(dtype), exact)
            for value in (2**53+1, np.iinfo(dtype).max):
                x = np.zeros((3, 3), dtype=dtype)
                x[1, 2] = value
                with self.assertRaisesRegex(ValueError, 'binary64'):
                    read(X=x)
                with self.assertRaisesRegex(ValueError, 'binary64'):
                    read(time=x[:, 2])

    def test_extended_and_extreme_values(self):
        for value in (np.inf, -np.inf, np.nan):
            with self.assertRaises(ValueError):
                read(time=np.array([0., value, 1.]))
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            value = np.nextafter(np.longdouble(1), np.longdouble(2))
            with self.assertRaises(ValueError):
                read(time=np.array([0, value, 2], dtype=np.longdouble))
        for value in (-2, 2, 257, 0.5, np.nan):
            with self.assertRaises(ValueError):
                read(y=np.full((3, 1), value))

    def test_metadata_shape_identity_and_indices(self):
        for fields in (dict(names=np.array([['G1', 's1_prev', 'ice1_prev']])),
                       dict(names=['G1', 'G1', 'ice1_prev']),
                       dict(names=['G1', 's2_prev2', 'ice1_prev']),
                       dict(names=['G1', 's0_prev', 'ice1_prev']),
                       dict(names=['G1', 's01_prev', 'ice1_prev']),
                       dict(names=['G1', 's1_prev', 'ice1']),
                       dict(channels=['S2']), dict(channels=[['S1']]),
                       dict(X=np.empty((3, 0)), names=np.array([], dtype='U1')),
                       dict(group=np.array([1., 1., np.nan]))):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                read(**fields)

    def test_duplicate_archive_members(self):
        stream = io.BytesIO()
        np.savez(stream, **one_channel())
        with zipfile.ZipFile(stream, 'a') as z, warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            z.writestr('X.npy', z.read('X.npy'))
        stream.seek(0)
        with self.assertRaises(ValueError):
            Trace.read(stream)

    def test_csv_uses_header_mapping_and_rejects_bad_polarity(self):
        rows = ['time,G1,vce1,ice1,S1,vfvd', '0,1,2,3,2,0', '1,0,4,5,1,0',
                '2,1,6,7,2,0', '3,0,8,9,0,0']
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            first, second = folder/'a.csv', folder/'b.csv'
            first.write_text('\n'.join(rows))
            second.write_text('\n'.join(','.join(r.split(',')[::-1]) for r in rows))
            prepare([first, second], folder/'combined.npz')
            data = Trace.read(folder/'combined.npz')
            np.testing.assert_array_equal(data.X[:2], data.X[2:])
            np.testing.assert_array_equal(data.y[:2], data.y[2:])
            for text in ('', '\n'.join(rows).replace('2,1,6', '2,0,6'),
                         '\n'.join(rows).replace('2,1,6', '2,.5,6')):
                first.write_text(text)
                with self.assertRaises(ValueError):
                    prepare([first], folder/'bad.npz')
                self.assertFalse((folder/'bad.npz').exists())


@unittest.skipUnless(importlib.util.find_spec('tkinter'), 'desktop requires Tkinter')
class DesktopInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from desktop import portswitch_desktop
        cls.app = portswitch_desktop

    def test_generic_analog_gates_and_time_policy_unchanged(self):
        x = one_channel()['X']
        x[0, 0] = .25
        data = read(X=x, time=[0., .001, .003])
        self.assertEqual(data.X[0, 0], .25)
        self.assertFalse(self.app.check_step(data, None))

    def test_binary_builtin_gates_even_without_timestamps(self):
        for field in ('G1', 'G1_prev', 'G1_prev2'):
            for value in (-.5, .25, 2.):
                x = one_channel()['X']
                x[0, 0] = value
                datum = read(names=[field, 's1_prev', 'ice1_prev'], X=x)
                for time in (None, datum.time):
                    trace = Trace(x, datum.names, datum.y, datum.channels, datum.group, time)
                    with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                        self.app.check_step(trace, 'ANPC-41')

    def test_all_bundles_before_writing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, step in self.app.BUNDLES.items():
                model = self.app.bundled(name)
                x = np.zeros((3, len(model['inputs'])))
                fields = dict(X=x, names=model['inputs'], channels=model['channels'],
                              y=np.zeros((3, len(model['channels']))), group=np.zeros(3),
                              time=np.arange(3)*step*1e-6)
                source = path/'trace.npz'
                np.savez(source, **fields)
                trace = self.app.load_trace([source])
                self.assertTrue(self.app.check_step(trace, name))
                self.app.check_schema(model, trace)
                for change in (dict(X=x[:, ::-1], names=model['inputs'][::-1]),
                               dict(time=fields['time']*2),
                               dict(channels=model['channels'][::-1])):
                    np.savez(source, **dict(fields, **change))
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        self.app.evaluate_bundle(name, source, path/'out')
                    self.assertFalse((path/'out').exists())

    def test_conflicts_are_recorded_without_relabeling(self):
        data = read(X=np.zeros((3, 3)))
        self.assertEqual(self.app.gate_conflicts(data), {'S1': 1})
        np.testing.assert_array_equal(data.y[:, 0], [1, 0, 2])
        self.assertEqual(self.app.gate_conflicts(read()), {})
