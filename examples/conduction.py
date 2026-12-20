"""Replay a path-preserving conduction search on one development sweep fold.

Run after sweep with the same development NPZ. No held-out file is accepted.
This reference implementation uses portable scalar feedback and may take
longer than the compiled kernel. It writes a research candidate and audit.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from examples.choose_shared import FORMATS, MODES, _read_model, shared
from examples.compare_fits import _operations, _validate, paired_scores, variants
from portswitch_sr.boolean_reuse import BOOL
from portswitch_sr.physics import Trace, predict
from portswitch_sr.search import permute
from portswitch_sr.sweep import _folds, _settings, _subset, _write


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _same(a, b):
    # Keep signed zero distinct, including in intermediate bindings.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def blocks(model, whole=False):
    """Return singletons and full orbits of the declared channel permutations."""
    n = len(model["channels"])
    orders = [permute(model["inputs"], spec, n)[1]
              for spec in model["search"]["symmetries"]]
    result = {tuple(range(n))} if whole else set()
    for j in range(n):
        found = {j}
        result.add((j,))
        while True:
            more = found | {order[k] - 1 for order in orders for k in found}
            if more == found:
                break
            found = more
        result.add(tuple(sorted(found)))
    return sorted(result)


def _split(rule, j):
    path = None
    if isinstance(rule, list) and len(rule) == 3 and rule[0] == "mul":
        _, rule, path = rule
        _require(isinstance(path, list) and len(path) == 3 and path[:2] == ["add", 1]
                 and isinstance(path[2], list) and len(path[2]) == 3
                 and path[2][:2] == ["and", ["pos", f"G{j+1}"]], "Unrecognized carrier path")
    _require((isinstance(rule, list) and rule and rule[0] in BOOL) or
             (type(rule) in (int, float) and rule in (0, 1)), "Expected Boolean conduction")
    return rule, path


def compatible(a, b):
    """Compare named definitions, without changing evaluation order in either model."""
    from portswitch_sr.export import _graph
    for model in (a, b):
        _graph(model)
    return _same(sorted(a.get("bindings", [])), sorted(b.get("bindings", [])))


def transplant(base, donor, ids):
    """Keep every carrier and shared binding in the receiving fitted model."""
    _require(compatible(base, donor), "Different intermediate definitions")
    for field in ("format", "inputs", "channels", "state_codes"):
        _require(_same(base.get(field), donor.get(field)), "Incompatible " + field)
    _require(_same(base["search"]["symmetries"], donor["search"]["symmetries"]),
             "Different symmetry maps")
    n = len(base["channels"])
    _require(len(base["rules"]) == len(donor["rules"]) == n and
             ids and len(set(ids)) == len(ids) and all(type(j) is int and 0 <= j < n for j in ids),
             "Invalid channel block")
    new = deepcopy(base)
    for j in ids:
        _, path = _split(new["rules"][j], j)
        on, _ = _split(donor["rules"][j], j)
        new["rules"][j] = deepcopy(on) if path is None else ["mul", deepcopy(on), path]
    return new


def _eligible(rows, n, before, after):
    _require(set(rows) == set(product(FORMATS, MODES)), "Incomplete precision or replay")
    gain = after < before
    ok = after <= before
    for (fmt, _), r in rows.items():
        _require(n > 0 and r["labels"] == n and
                 r["baseline_x_errors"] - r["fixed"] + r["regressed"] == r["x_errors"] ==
                 r["false_on"] + r["false_off"], "Invalid paired counts")
        ok &= not r["regressed"] and r["s_errors"] <= r["s_prior"]
        if fmt == "nominal":
            ok &= r["x_errors"] <= 9
            gain |= bool(r["fixed"]) or r["s_errors"] < r["s_prior"]
    return ok and gain


def _rank(rows, size, prior=False):
    x, s = ("baseline_x_errors", "s_prior") if prior else ("x_errors", "s_errors")
    return (max(rows["nominal", m][x] for m in MODES), max(r[x] for r in rows.values()),
            size, sum(r[s] for r in rows.values()))


def _shortlist(data, base, donor, quick):
    passing = {ids: False for ids in blocks(base, quick)
               if any(not _same(base["rules"][j], donor["rules"][j]) for j in ids)}
    for _, x in variants(data.X, data.names):
        if not passing:
            break
        a, b = [(predict(m, x) > 0) != (data.y > 0) for m in (base, donor)]
        for ids in list(passing):
            if (b[:, ids] & ~a[:, ids]).any():
                del passing[ids]
            elif (a[:, ids] & ~b[:, ids]).any():
                passing[ids] = True
    return [ids for ids, gain in passing.items() if quick or gain]


def run(development, sweep, output, seed, fold, quick=False):
    file, cv, out = map(Path, (development, sweep, output))
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use a new output directory")
    manifest = _read_model((cv / "manifest.json").read_bytes())
    digest = sha256(file.read_bytes()).hexdigest()
    _require(manifest["train_sha256"] == digest, "Different development data")
    data = Trace.read(file)
    plan = manifest["plan"]
    config, seeds = _settings(data, plan)
    folds = _folds(data, plan.get("families"))
    _require(manifest["folds"] == folds and seed in seeds and 0 <= fold < len(folds)
             and "base" in config and (("share" in config) if quick else len(seeds) > 1),
             "Invalid method, seed or fold")
    outer = folds[fold]
    fit = _subset(data, ~np.isin(data.group, outer))
    _validate(fit)

    def load(name, key):
        folder = cv / f"{name}-{key}-{fold}"
        start = _read_model((folder / "start.json").read_bytes())
        result = _read_model((folder / "result.json").read_bytes())
        raw = (folder / "model.json").read_bytes()
        h = sha256(raw).hexdigest()
        for r, field in [(start, "validation_groups"), (result, "groups")]:
            _require((r["name"], r["seed"], r["fold"], r[field]) == (name, key, fold, outer),
                     "Wrong sweep job")
        _require(h == result["model_sha256"] and start["config"] == config[name],
                 "Model or configuration mismatch")
        model = _read_model(raw)
        _operations(model, fit)
        _require(model["format"] in ('portswitch-sr/1', 'portswitch-sr/2') and model["search"]["seed"] == key and
                 model["search"]["symmetries"] == config[name].get("symmetries", []),
                 "Invalid fit provenance")
        return model, h

    base, parent = load("base", seed)
    prior, _, info = shared(base)
    donors = [("share", seed)] if quick else [("base", s) for s in seeds if s != seed]
    winner, best, selected = base, None, None
    audit, skipped = [], []
    for name, other in donors:
        donor, h = load(name, other)
        if not compatible(base, donor):
            skipped.append(dict(method=name, seed=other, reason="different bindings", sha256=h))
            continue
        for ids in _shortlist(fit, base, donor, quick):
            trial = transplant(base, donor, ids)
            graph, _, stats = shared(trial)
            _, records = paired_scores(prior, graph, fit)
            accept = _eligible(records, fit.y.size, info["ops"], stats["ops"])
            rank = _rank(records, stats["ops"])
            item = dict(method=name, seed=other, sha256=h, channels=[fit.channels[i] for i in ids],
                        rank=rank, eligible=accept, graph=stats,
                        training={f"{f}_{m}": r for (f, m), r in records.items()})
            audit.append(item)
            if accept and rank < (best or _rank(records, info["ops"], prior=True)):
                best, winner, selected = rank, trial, len(audit) - 1
                winner["composition"] = dict(source=other, method=name, recipient=seed,
                                              roles=ids, donor_sha=h, base_sha=parent)
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "model.json", winner)
    report = dict(scope="development fitting groups only", seed=seed, fold=fold,
                  training_groups=np.unique(fit.group).tolist(), excluded=outer,
                  development_sha256=digest, reference_sha256=parent, reference=info,
                  selected=selected, candidates=audit, skipped=skipped,
                  model_sha256=sha256((out / "model.json").read_bytes()).hexdigest())
    _write(out / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("development", "sweep", "output"):
        parser.add_argument(arg)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--quick", action="store_true", help="Use the same seed from the share method")
    try:
        result = run(**vars(parser.parse_args()))
    except (ValueError, KeyError, TypeError, OSError, IndexError, ArithmeticError) as exc:
        parser.error(str(exc))
    print("Selected candidate index", result["selected"])
