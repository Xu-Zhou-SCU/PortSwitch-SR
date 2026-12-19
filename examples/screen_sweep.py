"""Validate a post-fit selector on a completed grouped development sweep.

Use an original plan with two method ids, "base" and "compact". Supply the
same development NPZ used in sweep. The screen never reads a test file.
Only the report.json written after all folds complete contains CV totals.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from examples.compare_fits import compare, paired_scores
from portswitch_sr.physics import Trace
from portswitch_sr.sweep import _folds, _settings, _subset, _write


METHODS = ("base", "compact")
FORMATS = ("nominal", "fp32", "fp16", "sig4", "current32", "voltage32")
MODES = ("one_step", "feedback")
FIELDS = ("labels", "baseline_x_errors", "baseline_false_on", "baseline_false_off",
          "x_errors", "false_on", "false_off", "fixed", "regressed", "s_prior", "s_errors")


def _read(path):
    return json.loads(path.read_bytes())


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _models(cv, config, seed, index, groups):
    models, hashes = [], {}
    for name in METHODS:
        folder = cv / f"{name}-{seed}-{index}"
        start = _read(folder / "start.json")
        result = _read(folder / "result.json")
        for info, group_key in [(start, "validation_groups"), (result, "groups")]:
            _check((info["name"], info["seed"], info["fold"], info[group_key])
                   == (name, seed, index, groups), "Wrong fold identity")
        _check(start["config"] == config[name], "Fit configuration differs from plan")
        raw = (folder / "model.json").read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        _check(hashes[name] == result["model_sha256"], "Model digest mismatch")
        models.append(json.loads(raw))
    return models, hashes


def _grade(n):
    return "zero" if n == 0 else "tolerance" if n <= 9 else "over"


def _aggregate(evaluations, labels):
    """One seed only. Retain the original pair and the screened result."""
    rows = []
    for fmt, mode in product(FORMATS, MODES):
        key = f"{fmt}_{mode}"
        for method in ("compact", "screened"):
            counts = dict.fromkeys(FIELDS, 0)
            for fold in evaluations:
                r = fold["validation"][key]
                if method == "screened" and fold["selected"] == "base":
                    r = dict(r, false_on=r["baseline_false_on"], false_off=r["baseline_false_off"],
                             x_errors=r["baseline_x_errors"], s_errors=r["s_prior"],
                             fixed=0, regressed=0)
                for field in counts:
                    counts[field] += r[field]
            n = counts["x_errors"]
            prior = counts["baseline_x_errors"]
            _check(counts["labels"] == labels and n == counts["false_on"] + counts["false_off"]
                   and n == prior - counts["fixed"] + counts["regressed"]
                   and prior == counts["baseline_false_on"] + counts["baseline_false_off"],
                   "Incomplete or inconsistent paired counts")
            rows.append(dict(precision=fmt, mode=mode, method=method, **counts,
                             status=_grade(n), baseline_status=_grade(prior)))
    return rows


def run(development, plan_path, sweep, directory):
    """Recompute pair scores. Existing sweep error summaries never select a fit."""
    development, plan_path, sweep, directory = map(Path, (development, plan_path, sweep, directory))
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Use a new output directory: {directory}")
    digest = sha256(development.read_bytes()).hexdigest()
    plan, manifest = _read(plan_path), _read(sweep / "manifest.json")
    _check(plan == manifest["plan"] and digest == manifest["train_sha256"],
           "Wrong development trace or sweep plan")
    data = Trace.read(development)
    config, seeds = _settings(data, plan)
    _check(set(config) == set(METHODS), "Supply exactly base and compact methods")
    folds = _folds(data, plan.get("families"))
    _check(folds == manifest["folds"] and data.y.size == manifest["labels"]
           and manifest["jobs"] == len(seeds) * len(folds) * 2, "Invalid sweep coverage")
    summary = _read(sweep / "summary.json")
    planned = set(product(METHODS, seeds, range(len(folds))))
    observed = [(r["name"], r["seed"], r["fold"]) for r in summary["results"]]
    _check(summary["failures"] == [] and len(observed) == len(planned)
           and set(observed) == planned, "Failed, duplicate or missing sweep trials")
    for r in summary["results"]:
        job = sweep / f"{r['name']}-{r['seed']}-{r['fold']}"
        _check(r == _read(job / "result.json"), "Trial differs from sweep summary")
    directory.mkdir(parents=True, exist_ok=False)
    choices = []
    for seed, index in product(seeds, range(len(folds))):
        groups = folds[index]
        models, hashes = _models(sweep, config, seed, index, groups)
        train = _subset(data, ~np.isin(data.group, groups))
        choice = compare(*models, train)
        choices.append(dict(seed=seed, fold=index, validation_groups=groups, models=hashes,
                            training_groups=np.unique(train.group).tolist(),
                            selected="compact" if choice["decision"]["use_trial"] else "base",
                            decision=choice["decision"], base_ops=choice["prior_ops"],
                            compact_ops=choice["trial_ops"], training=choice["records"]))
    frozen = directory / "choices.json"
    _write(frozen, dict(development_sha256=digest, plan=plan, choices=choices))
    choice_hash = sha256(frozen.read_bytes()).hexdigest()

    # No ranking or model selection in the validation pass.
    results = []
    for seed in seeds:
        evaluated = []
        for item in (v for v in choices if v["seed"] == seed):
            groups = item["validation_groups"]
            models, hashes = _models(sweep, config, seed, item["fold"], groups)
            _check(hashes == item["models"], "Model changed during validation")
            outer = _subset(data, np.isin(data.group, groups))
            _, records = paired_scores(*models, outer)
            evaluated.append(dict(fold=item["fold"], groups=groups, selected=item["selected"],
                                  validation={f"{f}_{m}": r for (f, m), r in records.items()}))
        results.append(dict(seed=seed, totals=_aggregate(evaluated, data.y.size), folds=evaluated))
    _check(sha256(frozen.read_bytes()).hexdigest() == choice_hash and
           sha256(development.read_bytes()).hexdigest() == digest, "Input changed during audit")
    report = dict(scope="development_grouped_cv", choices_sha256=choice_hash,
                  development_sha256=digest, results=results)
    _write(directory / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "plan", "sweep", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        report = run(args.development, args.plan, args.sweep, args.output)
    except (KeyError, ValueError, TypeError, ArithmeticError, OSError) as exc:
        parser.error(str(exc))
    for entry in report["results"]:
        for row in entry["totals"]:
            if row["precision"] == "nominal" and row["method"] == "screened":
                print("seed", entry["seed"], row["mode"], "X", row["baseline_x_errors"],
                      "->", row["x_errors"], row["status"], "added", row["regressed"])


if __name__ == "__main__":
    main()
