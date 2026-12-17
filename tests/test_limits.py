"""Exercise exact counting, coverage, replay and the CLI exit contract."""
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.check_limits import main
from portswitch_sr.audit import compare_x
from portswitch_sr.physics import Trace, model_cost, predict, recursive_predictions, _scores
from portswitch_sr.sweep import _subset, _summarize


def write(path, data):
    path.write_text(json.dumps(data), encoding='utf8')


class TestLimits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root/'trace.npz'
        self.report = self.root/'report.json'
        self.old = self.root/'old.json'
        self.new = self.root/'new.json'
        self.inputs = ['G1', 'vce1_prev', 'vce1_prev2', 'ice1_prev', 'ice1_prev2', 's1_prev']
        self.channels = ['S1']
        self.audit_args = ['audit', self.report, self.trace, self.old, self.new]

    def call(self, *args):
        output, error = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            code = main(list(map(str, args)))
        self.message = error.getvalue()
        self.out = json.loads(output.getvalue()) if output.getvalue() else None
        return code

    def model(self, rule):
        return dict(inputs=self.inputs, channels=self.channels, rules=[rule])

    def fixture(self, errors=9, feedback=False):
        X = np.zeros((12, len(self.inputs)))
        X[:errors, -1] = 1
        if feedback:
            X[:, -1] = 0
            X[[0, 6], -1] = 1
        np.savez(self.trace, X=X, names=self.inputs, channels=self.channels,
                 group=np.repeat([2, 5], 6), y=np.zeros((12, 1), dtype=int))
        d = Trace.read(self.trace)
        old, new = self.model(1), self.model('s1_prev')
        write(self.old, old)
        write(self.new, new)
        report = {}
        for name, replay in [('one_step', lambda m, t: predict(m, t.X)),
                             ('feedback', recursive_predictions)]:
            report[name] = compare_x(d.y, replay(old, d), replay(new, d), d.channels, d.group)
        report['x_status'] = ('nonzero' if any(r['x_errors'] for r in report.values())
                              else 'zero_on_supplied_traces')
        write(self.report, report)
        return d, report

    def batch(self):
        d, _ = self.fixture()
        plan = dict(seeds=[3, 7], methods=dict(clean={}, other={}))
        folds = [[2], [5]]
        write(self.root/'manifest.json', dict(plan=plan, folds=folds, labels=12, jobs=8,
              train_sha256=sha256(self.trace.read_bytes()).hexdigest()))
        results = []
        for name in plan['methods']:
            for seed in plan['seeds']:
                for k, groups in enumerate(folds):
                    job = self.root/f'{name}-{seed}-{k}'
                    job.mkdir()
                    model = self.model(int(name == 'other' and (seed == 7 or k == 0)))
                    part = _subset(d, d.group == groups[0])
                    pred = predict(model, part.X)
                    np.save(job/'prediction.npy', pred)
                    write(job/'model.json', model)
                    write(job/'start.json', dict(name=name, seed=seed, fold=k,
                          config={}, validation_groups=groups))
                    write(job/'archive.json', {'S1.on': {}})
                    result = dict(name=name, seed=seed, fold=k, groups=groups,
                        nodes=model_cost(model), model_sha256=sha256((job/'model.json').read_bytes()).hexdigest(),
                        one_step=_scores(part, pred), feedback=_scores(part, recursive_predictions(model, part)))
                    write(job/'result.json', result)
                    results.append(result)
        summary = dict(results=results, failures=[], methods=_summarize(
            results, plan['methods'], plan['seeds'], folds))
        write(self.root/'summary.json', summary)
        return ['sweep', self.root, self.trace]

    def test_boundaries_and_feedback(self):
        # A gate expression makes the two modes independent of recorded state.
        for n, status in [(0,'zero'), (1,'within_limit'), (9,'within_limit'), (10,'over_limit')]:
            d, _ = self.fixture(n)
            d.X[:, 0] = d.X[:, -1]
            np.savez(self.trace, X=d.X, names=d.names, channels=d.channels,
                     group=d.group, y=d.y)
            model = self.model('G1')
            write(self.new, model)
            row = compare_x(d.y, np.ones_like(d.y), predict(model, d.X), d.channels, d.group)
            write(self.report, dict(one_step=row, feedback=row,
                  x_status='nonzero' if n else 'zero_on_supplied_traces'))
            self.assertEqual(self.call(*self.audit_args), int(n > 9), self.message)
            selected = [r for r in self.out['records'] if r['selected']]
            self.assertEqual([(r['status'], r['x_errors']) for r in selected], [(status,n)]*2)
            self.assertEqual(self.call(*self.audit_args, '--limit', 0), int(n > 0))
        self.fixture(feedback=True)
        self.assertEqual(self.call(*self.audit_args), 1)
        self.assertEqual([r['x_errors'] for r in self.out['records'] if r['selected']], [2,12])

    def test_audit_rejects_partial_or_inconsistent_evidence(self):
        for field in ('mode', 'group', 'channel', 'fraction', 'status', 'duplicate'):
            with self.subTest(field=field):
                _, r = self.fixture()
                if field == 'mode':
                    del r['feedback']
                elif field == 'group':
                    del r['one_step']['by_group']['2']
                elif field == 'channel':
                    del r['feedback']['by_group']['5']['by_channel']['S1']
                elif field == 'fraction':
                    r['one_step']['x_errors'] = 9.0
                elif field == 'status':
                    r['x_status'] = 'zero_on_supplied_traces'
                write(self.report, r)
                if field == 'duplicate':
                    self.report.write_text('{"x_status":"nonzero",' + json.dumps(r)[1:], encoding='utf8')
                self.assertEqual(self.call(*self.audit_args), 2)
                self.assertIsNone(self.out)

    def test_separate_seeds_modes_and_methods(self):
        cmd = self.batch()
        self.assertEqual(self.call(*cmd), 1, self.message)
        self.assertEqual(len(self.out['records']), 8)
        self.assertEqual([r['x_errors'] for r in self.out['records']], [0,0,0,0,6,6,12,12])
        self.assertEqual(self.call(*cmd, '--method', 'clean'), 0)
        self.assertEqual(self.call(*cmd, '--method', 'unknown'), 2)
        self.assertEqual(self.call(*cmd, '--limit', 12), 0)
        self.assertEqual(self.call(*cmd, '--limit', -1), 2)
        self.assertEqual(self.call(*cmd, '--out', self.trace), 2)

    def test_unselected_missing_artifacts_and_tampering(self):
        cmd = self.batch() + ['--method', 'clean']
        for key in ('other-3-1/result.json', 'other-3-0/model.json', 'other-7-1/prediction.npy',
                    'other-7-0/start.json', 'other-3-0/archive.json', 'summary.json', 'trace.npz'):
            with self.subTest(key=key):
                p = self.root/key
                original = p.read_bytes()
                p.unlink()
                self.assertEqual(self.call(*cmd), 2)
                p.write_bytes(original)
        model = self.root/'other-3-0/model.json'
        model.write_bytes(model.read_bytes() + b' ')
        self.assertEqual(self.call(*cmd), 2)
        model.write_bytes(model.read_bytes()[:-1])
        np.save(self.root/'other-3-0/prediction.npy', np.zeros((6, 1), dtype=np.int8))
        self.assertEqual(self.call(*cmd), 2)


if __name__ == '__main__':
    unittest.main()
