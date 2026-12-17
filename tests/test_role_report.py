import json
from pathlib import Path
import tempfile
import unittest

from portswitch_sr.role_report import make_report, render, write_report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(inputs=['G1', 'G2'], channels=['S1', 'S2'],
                          rules=[['pos', 'G1'], ['pos', 'G2']])
        self.maps = [dict(channels=q) for q in ([1, 2], [2, 1])]

    def test_linked_report(self):
        row = make_report(self.model, self.maps, '<script>')
        page = render(row)
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertEqual(1, row['strict']['role_references'])
        self.assertEqual(2, len(row['strict']['whole']))
        for i in row['roots']:
            self.assertIn(f'id="n{i}"', page)
            self.assertIn(f'href="#n{i}"', page)

    def test_files_and_overwrite(self):
        with tempfile.TemporaryDirectory() as p:
            write_report(p, self.model, self.maps, 'sample')
            row = json.loads((Path(p)/'roles.json').read_bytes())
            self.assertEqual(2, row['relaxed']['operators'])
            self.assertEqual((Path(p)/'roles.html').read_text('utf8'), render(row)+'\n')
            with self.assertRaises(FileExistsError):
                write_report(p, self.model, self.maps, 'sample')
