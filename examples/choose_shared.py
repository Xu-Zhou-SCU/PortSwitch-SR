"""Compare complete fitted models on development trajectories only.

Run from the repository root:
    python -m examples.choose_shared train.npz reference.json new_dir a.json b.json

All models must have been fit without the evaluation set. The result is
one intact model. Even an exact match on these traces requires independent
validation and target-specific timing before deployment.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

from examples.compare_fits import paired_scores, _operations
from portswitch_sr.compact import factored_kernel
from portswitch_sr.export import _graph
from portswitch_sr.physics import Trace
from portswitch_sr.simplify import simplify


FORMATS = ("nominal", "fp32", "fp16", "sig4", "voltage32", "current32")
MODES = ("one_step", "feedback")


def shared(model):
    """Return the graph actually used for C export, source and static counts."""
    graph, source, _ = factored_kernel(simplify(model))
    ops = sum(node[0] not in ("input", "literal") for node in _graph(graph)[0])
    raw = source.encode("ascii")
    return graph, source, dict(ops=ops, source_bytes=len(raw),
                               source_sha256=sha256(raw).hexdigest())


def decision(records, reference_ops, trial_ops):
    """Require complete development coverage and identical path predictions."""
    if set(records) != set(product(FORMATS, MODES)):
        raise ValueError("Missing precision or replay")
    if any(type(n) is not int or n < 0 for n in (reference_ops, trial_ops)):
        raise ValueError("Invalid shared graph size")
    reasons = set()
    if trial_ops >= reference_ops:
        reasons.add("no_reduction")
    size = None
    keys = ("labels", "baseline_x_errors", "x_errors", "false_on", "false_off",
            "fixed", "regressed", "s_prior", "s_errors", "s_diff")
    for (fmt, _), row in records.items():
        if any(type(row.get(k)) is not int or row[k] < 0 for k in keys):
            raise ValueError("Invalid comparison counts")
        n, old, x, on, off, fixed, added, before, after, changed = (row[k] for k in keys)
        size = n if size is None else size
        if (not n or n != size or not fixed <= old <= before <= n or
                not added <= x <= after <= n or added + old > n or
                old - fixed + added != x or on + off != x or
                not fixed + added <= changed <= n or abs(before - after) > changed):
            raise ValueError("Inconsistent paired counts")
        if changed:
            reasons.add("different_states")
        if fmt == "nominal" and x > 9:
            reasons.add("over_limit")
    return dict(eligible=not reasons, reasons=sorted(reasons))


def choose(results):
    """Return a model digest or None to retain the reference."""
    return min(((r["ops"], r["source_bytes"], r["sha256"])
                for r in results if r["decision"]["eligible"]), default=(None,) * 3)[2]


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate model field")
    return result


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite model number")
    return value


def _read_model(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)


def run(development, reference, output, candidates):
    directory = Path(output)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError("Use a new directory")
    if not candidates:
        raise ValueError("Supply at least one fitted model")
    development = Path(development)
    digest = sha256(development.read_bytes()).hexdigest()
    data = Trace.read(development)
    raw = Path(reference).read_bytes()
    base = _read_model(raw)
    _operations(base, data)
    prior, _, control = shared(base)
    primary = sha256(raw).hexdigest()
    available = {primary: raw}
    results = []
    for path in candidates:
        payload = Path(path).read_bytes()
        key = sha256(payload).hexdigest()
        if key in available:
            raise ValueError("Repeated model file")
        available[key] = payload
        model = _read_model(payload)
        _operations(model, data)
        graph, _, info = shared(model)
        _, records = paired_scores(prior, graph, data)
        outcome = decision(records, control["ops"], info["ops"])
        results.append(dict(**info, sha256=key, decision=outcome,
                            records={f"{f}_{m}": r for (f, m), r in records.items()}))
    selected = choose(results) or primary
    report = dict(scope="development_only", development_sha256=digest,
                  reference=dict(**control, sha256=primary), candidates=results,
                  selected_sha256=selected)
    if sha256(development.read_bytes()).hexdigest() != digest:
        raise ValueError("Development input changed during replay")
    text = json.dumps(report, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "model.json").open("xb") as handle:
        handle.write(available[selected])
    with (directory / "report.json").open("x", encoding="utf8") as handle:
        handle.write(text + "\n")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("development", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("candidates", nargs="+", type=Path)
    try:
        report = run(**vars(cli.parse_args(argv)))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError) as exc:
        cli.error(str(exc))
    print("Selected SHA-256", report["selected_sha256"])


if __name__ == "__main__":
    main()
