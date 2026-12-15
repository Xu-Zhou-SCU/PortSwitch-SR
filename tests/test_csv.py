import tempfile
import unittest
from pathlib import Path
import numpy as np
from portswitch_sr.csvio import prepare
from portswitch_sr.physics import Trace


class CsvTest(unittest.TestCase):
    def test_no_group_or_step_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b,c = (Path(folder)/name for name in ('a.csv','b.csv','rows.npz'))
            header = 'time,G1,vce1,ice1,S1,vce2,ice2,S2,vfvd\n'
            rows = '0,1,1,3,2,4,5,0,0\n1,0,2,4,1,5,6,1,0\n2,1,3,5,2,6,7,1,0\n3,0,4,6,0,7,8,0,0\n'
            a.write_text(header+rows)
            b.write_text(header+rows.replace('0,1,1,3','0,1,7,3'))
            prepare([a,b],c)
            d = Trace.read(c)
            np.testing.assert_array_equal(d.group,[0,0,1,1])
            np.testing.assert_array_equal(d.X[:,d.names.index("vce1_prev2")],[1,2,7,2])
            np.testing.assert_array_equal(d.X[:,d.names.index("ice1_prev")],[4,5,4,5])
            np.testing.assert_array_equal(d.y[:,1],[1,0,1,0])
            with self.assertRaises(FileExistsError):
                prepare([a],c)
            b.write_text(header+rows.replace('1,0,2,4,1','1,0,2,4,2'))
            with self.assertRaises(ValueError):
                prepare([a,b], Path(folder)/"bad.npz")
