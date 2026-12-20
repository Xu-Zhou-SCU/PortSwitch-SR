"""Use contradictory outer labels to test isolation of the transfer selector."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples import conduction as c


def fit(seed, inputs, rules):
    return dict(format="portswitch-sr/1", inputs=inputs, rules=rules,
                state_codes=dict(off=0, diode=1, igbt=2),
                channels=[f"S{i+1}" for i in range(len(rules))],
                search=dict(symmetries=[], seed=seed))


class Transfer(unittest.TestCase):
    def test_orbits(self):
        names = [f"G{i}" for i in range(1, 6)]
        m = fit(3, names, [["pos", k] for k in names])
        m["search"]["symmetries"] = [dict(channels=[2, 3, 1, 5, 4])]
        self.assertEqual(c.blocks(m), [(0,), (0, 1, 2), (1,), (2,), (3,), (3, 4), (4,)])
        self.assertIn(tuple(range(5)), c.blocks(m, True))
        m["search"]["symmetries"][0]["channels"][0] = 1
        with self.assertRaises(ValueError):
            c.blocks(m)

    def test_path_unchanged(self):
        path = ["add", 1, ["and", ["pos", "G1"], ["pos", "ice1_prev"]]]
        model = fit(4, ["G1", "ice1_prev"], [["mul", ["pos", "G1"], path]])
        donor = deepcopy(model)
        donor["rules"] = [["neg", "ice1_prev"]]
        recipient = c.transplant(model, donor, [0])
        self.assertEqual(recipient["rules"], [["mul", donor["rules"][0], path]])
        self.assertEqual(model["rules"][0][1], ["pos", "G1"])
        self.assertEqual(c.transplant(donor, model, [0])["rules"], [["pos", "G1"]])
        path[2][1] = ["pos", "ice1_prev"]
        with self.assertRaises(ValueError):
            c.transplant(model, donor, [0])

    def test_binding_order_and_sign(self):
        a = fit(1, ["G1"], [["pos", "G1"]])
        a.update(format="portswitch-sr/2", bindings=[["a", 0.0], ["b", "G1"]])
        b = deepcopy(a)
        b["bindings"].reverse()
        self.assertTrue(c.compatible(a, b))
        b["bindings"][1][1] = -0.0
        self.assertFalse(c.compatible(a, b))
        with self.assertRaises(ValueError):
            c.transplant(a, b, [0])
        b["bindings"][0][1] = "a"
        with self.assertRaises(ValueError):
            c.compatible(a, b)

    def test_all_pressures_required(self):
        rows = {k: dict(labels=15, baseline_x_errors=1, fixed=1, regressed=0,
                        x_errors=0, false_on=0, false_off=0, s_prior=1, s_errors=0)
                for k in product(c.FORMATS, c.MODES)}
        self.assertTrue(c._eligible(rows, 15, 3, 3))
        self.assertFalse(c._eligible(rows, 15, 3, 4))
        r = rows["fp16", "feedback"]
        r.update(regressed=1, x_errors=1, false_on=1, s_errors=1)
        self.assertFalse(c._eligible(rows, 15, 3, 3))
        rows.pop(("sig4", "one_step"))
        with self.assertRaises(ValueError):
            c._eligible(rows, 15, 3, 3)

    def test_isolated_sweep(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        trace = d / "dev.npz"
        names = ["G1", "G1_prev", "vce1_prev", "vce1_prev2", "ice1_prev", "ice1_prev2"]
        np.savez(trace, X=np.ones((8, len(names))), group=np.repeat([0, 1], 4),
                 channels=["S1"], names=names, y=np.repeat([0, -1], 4)[:, None])
        cfg = dict(iterations=0, steps=0, tune=False)
        plan = dict(seeds=[2, 7], methods=dict(base={}, share={}), common=cfg)
        c._write(d / "manifest.json", dict(plan=plan, train_sha256=sha256(trace.read_bytes()).hexdigest(),
                                            folds=[[0], [1]]))
        for method, seed in [("base", 2), ("base", 7), ("share", 2)]:
            dest = d / f"{method}-{seed}-0"
            dest.mkdir()
            info = dict(name=method, seed=seed, fold=0)
            rule = "neg" if seed == 2 and method == "base" else "pos"
            c._write(dest / "model.json", fit(seed, names, [[rule, "G1"]]))
            c._write(dest / "start.json", dict(**info, validation_groups=[0], config=cfg))
            c._write(dest / "result.json", dict(**info, groups=[0], one_step={"x_errors": 9999},
                                                model_sha256=sha256((dest / "model.json").read_bytes()).hexdigest()))
        for quick in [False, True]:
            out = d / str(quick)
            r = c.run(trace, d, out, 2, 0, quick)
            self.assertEqual((r["training_groups"], r["excluded"], r["selected"]), ([1], [0], 0))
            self.assertEqual(json.loads((out / "model.json").read_bytes())["rules"], [["pos", "G1"]])
            self.assertEqual(len(r["candidates"][0]["training"]), 12)
            with self.assertRaises(FileExistsError):
                c.run(trace, d, out, 2, 0, quick)
        (dest / "model.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            c.run(trace, d, d / "tampered", 2, 0, True)
