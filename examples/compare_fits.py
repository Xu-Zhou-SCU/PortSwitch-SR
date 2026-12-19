"""Choose between two trained fits on the same development trace.

    python -m examples.compare_fits prior.json trial.json development.npz new_output

Supply only development trajectories. The comparison cannot establish
how the two models were trained. Each group starts a new feedback replay.
Electrical histories always come from recorded values. The selected JSON
is copied unchanged. Operator counts refer to the simplified export graph.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from examples.late_guard import select
from portswitch_sr.audit import _group_rows, compare_x
from portswitch_sr.export import _graph
from portswitch_sr.physics import Trace, predict, recursive_predictions
from portswitch_sr.simplify import simplify


def fields(names):
    voltage, current = [], []
    for j, name in enumerate(names):
        if re.fullmatch(r"(vce\d+|Udcp\d+|Udcn\d+|udc)_prev\d*", name):
            voltage.append(j)
        elif re.fullmatch(r"(ice\d+|io\d*)_prev\d*", name):
            current.append(j)
        elif not re.fullmatch(r"G\d+(_prev\d*)?|s\d+_prev\d*|vfvd", name):
            raise ValueError(f"Unknown history field {name}")
    return dict(voltage=voltage, current=current, both=sorted(voltage + current))


def quant(a, fmt):
    """Round one electrical field and return its values as binary64."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if fmt in ("binary16", "binary32"):
            out = a.astype("float" + fmt[6:]).astype(float)
        elif fmt == "sig4":
            z = abs(a)
            powers = np.floor(np.log10(z, where=z > 0, out=np.zeros_like(z)))
            scale = np.power(10., 3 - powers)
            b = a * scale
            y = np.rint(b)
            out = y / scale
            # Decimal ties and extreme scales need correctly rounded formatting.
            uncertain = (abs(abs(b - y) - .5) < 1e-9) | (scale < 1) | (scale > 1e20)
            if uncertain.any():
                out[uncertain] = np.fromiter((format(v, ".4g") for v in a[uncertain]), float)
        else:
            raise ValueError("Unknown precision")
    if not np.isfinite(out).all():
        raise ValueError(f"Nonfinite history after {fmt} conversion")
    return out


def variants(x, names):
    cols = fields(names)
    yield "nominal", x
    for name, fmt, subset in (
        ("fp32", "binary32", "both"), ("fp16", "binary16", "both"),
        ("sig4", "sig4", "both"), ("voltage32", "binary32", "voltage"),
        ("current32", "binary32", "current"),
    ):
        y = x.copy()
        for j in cols[subset]:
            y[:, j] = quant(x[:, j], fmt)
        yield name, y


def _validate(data):
    if (data.X.ndim != 2 or not data.X.size or data.X.shape[1] != len(data.names)
            or data.X.dtype != np.float64 or not np.isfinite(data.X).all()
            or np.ma.is_masked(data.X) or data.y.shape != (len(data.X), len(data.channels))):
        raise ValueError("Expected a finite binary64 input matrix and aligned labels")
    if data.time is not None and (data.time.shape != (len(data.X),)
                                  or not np.isfinite(data.time).all()):
        raise ValueError("Expected one finite time per row")
    # Materialize the grouping once. Validation and all twelve paired
    # summaries must visit the same rows, including single-row groups.
    groups = list(_group_rows(data.group, len(data.X)))
    for _, ix in groups:
        if np.any(np.diff(ix) != 1):
            raise ValueError("Each group must form one contiguous block")
        if data.time is not None and np.any(np.diff(data.time[ix]) <= 0):
            raise ValueError("Time must increase within each group")
    for j, name in enumerate(data.names):
        if name.startswith("G") and not np.isin(data.X[:, j], [0, 1]).all():
            raise ValueError("Current and previous gates must be binary")
        if name.startswith("s") and not np.isin(data.X[:, j], [0, 1, 2]).all():
            raise ValueError("Invalid state memory")
        if name == "vfvd" and (data.X[:, j] < 0).any():
            raise ValueError("Negative forward drop")
    return groups


def _operations(model, data):
    if (not isinstance(model, dict) or model.get("inputs") != data.names
            or model.get("channels") != data.channels or "rules" not in model):
        raise ValueError("Model and trace schemas must agree in name and order")
    if "state_codes" in model and model["state_codes"] != dict(off=0, diode=1, igbt=2):
        raise ValueError("Incompatible state codes")
    nodes, _ = _graph(simplify(model))
    return sum(node[0] not in ("input", "literal") for node in nodes)


def _paired(data, prior, trial, groups):
    stats = compare_x(data.y, prior, trial, data.channels, data.group)

    def add(block, y, a, b):
        block.update(s_prior=int(np.count_nonzero(a != y)),
                     s_errors=int(np.count_nonzero(b != y)),
                     s_diff=int(np.count_nonzero(a != b)),
                     s_fixed=int(np.count_nonzero((a != y) & (b == y))),
                     s_regressed=int(np.count_nonzero((a == y) & (b != y))))

    def summarize(block, y, a, b):
        add(block, y, a, b)
        for j, channel in enumerate(data.channels):
            add(block["by_channel"][channel], y[:, j], a[:, j], b[:, j])

    summarize(stats, data.y, prior, trial)
    for key, ix in groups:
        summarize(stats["by_group"][key], data.y[ix], prior[ix], trial[ix])
    return stats


def paired_scores(prior, trial, data):
    """Compare complete fits using a development Trace loaded with Trace.read."""
    groups = _validate(data)
    models = (prior, trial)
    ops = [_operations(m, data) for m in models]
    records = {}
    for fmt, x in variants(data.X, data.names):
        replay = Trace(x, data.names, data.y, data.channels, data.group, data.time)
        input_hash = sha256(np.ascontiguousarray(x)).hexdigest()
        for mode in ("one_step", "feedback"):
            a, b = [predict(m, x) if mode == "one_step" else recursive_predictions(m, replay)
                    for m in models]
            item = _paired(data, a, b, groups)
            item.update(input_hash=input_hash,
                        prior_hash=sha256(np.ascontiguousarray(a)).hexdigest(),
                        trial_hash=sha256(np.ascontiguousarray(b)).hexdigest())
            records[fmt, mode] = item
    return ops, records


def compare(prior, trial, data):
    """Use the development-only selector on a complete pair of fits."""
    ops, records = paired_scores(prior, trial, data)
    decision = select(records, *ops)
    return dict(scope="development", decision=decision,
                selected="trial" if decision["use_trial"] else "prior",
                prior_ops=ops[0], trial_ops=ops[1],
                records={f"{fmt}_{mode}": item for (fmt, mode), item in records.items()})


def run(prior, trial, development, directory):
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Use a new output directory: {directory}")
    raw = {"prior": Path(prior).read_bytes(), "trial": Path(trial).read_bytes()}
    trace = Trace.read(development)
    report = compare(json.loads(raw["prior"]), json.loads(raw["trial"]), trace)
    report["sha256"] = {name: sha256(value).hexdigest() for name, value in raw.items()}
    report["sha256"]["development"] = sha256(Path(development).read_bytes()).hexdigest()
    text = json.dumps(report, indent=2, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "model.json").open("xb") as f:
        f.write(raw[report["selected"]])
    with (directory / "report.json").open("x", encoding="utf8") as f:
        f.write(text + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare fitted models on development data only")
    for name in ("prior", "trial", "development", "directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run(**vars(args))
    except (ValueError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))
    print("Selected", result["selected"], "with reasons", result["decision"]["reasons"])


if __name__ == "__main__":
    main()
