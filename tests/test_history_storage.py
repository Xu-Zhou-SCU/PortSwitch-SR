import itertools
import unittest

import numpy as np

from portswitch_sr.history_storage import FAMILIES, groups, pack_history, unpack_history


class HistoryStorageTests(unittest.TestCase):
    names = ['G1', 'G2', 'ice1_prev', 'ice2_prev', 'ice1_prev2', 'ice2_prev2',
             'vce1_prev', 'vce2_prev', 'io_prev', 'io_prev2', 'udc_prev',
             's1_prev', 's2_prev', 'vfvd', 'custom_prev']

    def setUp(self):
        self.x = np.random.default_rng(17).normal(size=(64, len(self.names)))
        self.x[0, :] = -0.
        self.x[1, :] = 2.**-27

    def test_all_widths_and_polarity(self):
        select = [1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 12, 11, 13, 14]
        def swap(values):
            x = values[:, select]
            x[:, [8, 9]] *= -1.
            return x
        for widths in itertools.product((16, 32, 64), repeat=4):
            fmt = dict(zip(FAMILIES, widths))
            blocks = pack_history(self.x, self.names, fmt)
            y = unpack_history(blocks, self.names)
            z = unpack_history(pack_history(swap(self.x), self.names, fmt), self.names)
            np.testing.assert_array_equal(swap(y).view(np.uint64), z.view(np.uint64))
            for field, indices in groups(self.names).items():
                self.assertEqual(blocks[field].dtype.itemsize * 8, fmt.get(field, 64))
                expected = self.x[:, indices].astype('float'+str(fmt.get(field, 64))).astype(float)
                np.testing.assert_array_equal(y[:, indices].view(np.uint64), expected.view(np.uint64))

    def test_schema_and_storage_errors(self):
        fmt = dict.fromkeys(FAMILIES, 16)
        parts = pack_history(self.x, self.names, fmt)
        with self.assertRaises(ValueError):
            unpack_history(parts, self.names[::-1])
        with self.assertRaises(ValueError):
            unpack_history(dict(parts, port_i=parts['port_i'][:1]), self.names)
        with self.assertRaises(ValueError):
            unpack_history(dict(parts, other=parts['other'].astype('float32')), self.names)
        with self.assertRaises(ValueError):
            groups(['ice1_prev', 'ice1_prev'])
        with self.assertRaises(ValueError):
            pack_history(self.x, self.names, dict(fmt, port_i=12))
        with self.assertRaises(ValueError):
            pack_history(self.x.astype(complex), self.names, fmt)
        self.x[0, 3] = 1e7
        with self.assertRaises(ValueError):
            pack_history(self.x, self.names, fmt)
        self.x[0, 3] = np.nan
        with self.assertRaises(ValueError):
            pack_history(self.x, self.names, fmt)
