"""Command line for discovery, isolated replay, and deployment."""
import argparse
from pathlib import Path
import json
from .physics import Trace, replay, recursive_replay
from .search import fit
from .export import export
from .csvio import prepare


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def unique_fields(pairs):
    """Reject duplicate plan keys instead of silently dropping a method or option."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate plan key {key!r}")
        result[key] = value
    return result


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="portswitch-sr")
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("prepare", help="Convert raw CSV trajectories of any port count.")
    convert.add_argument("files", type=Path, nargs="+")
    convert.add_argument("--out", type=Path, required=True)
    train = commands.add_parser("fit", help="Fit on a training NPZ. Never opens test data.")
    train.add_argument("train", type=Path)
    train.add_argument("--config", type=Path, help="JSON keyword arguments to search.fit")
    train.add_argument("--iterations", type=int, help="PySR iterations. 0 runs Boolean refinement only.")
    train.add_argument("--out", type=Path, required=True)
    sweep = commands.add_parser("sweep", help="Compare methods by grouped cross-validation on development data.")
    sweep.add_argument("train", type=Path, help="Development NPZ with two or more whole groups.")
    sweep.add_argument("--plan", required=True, type=Path, help="JSON methods, seeds and optional common settings/families.")
    sweep.add_argument("--workers", type=int, default=1, help="Maximum spawned processes (default 1).")
    sweep.add_argument("--out", required=True, type=Path, help="New output directory.")
    sweep.add_argument("--require-zero-x", action="store_true",
                       help="Exit 1 if any measured method has an X error in either validation replay.")
    check = commands.add_parser("evaluate", help="Replay a saved model with its exact input schema.")
    check.add_argument("model", type=Path)
    check.add_argument("test", type=Path)
    check.add_argument("--recursive", action="store_true", help="Feed back predicted path states")
    check.add_argument("--out", type=Path)
    audit = commands.add_parser("audit", help="Compare X by channel and group in both replay modes.")
    audit.add_argument("baseline", type=Path)
    audit.add_argument("candidate", type=Path)
    audit.add_argument("test", type=Path)
    audit.add_argument("--out", type=Path)
    audit.add_argument("--require-zero-x", action="store_true",
                       help="Exit 1 for any candidate X error on the supplied trajectories.")
    generate = commands.add_parser("export")
    generate.add_argument("model", type=Path)
    generate.add_argument("--out", type=Path, required=True)
    compact = commands.add_parser("compact", help="Simplify and export all kernels to a fresh directory.")
    compact.add_argument("model", type=Path)
    compact.add_argument("--out", type=Path, required=True)
    sym = commands.add_parser("symmetry", help="Screen signed permutations on development trajectories.")
    sym.add_argument("model", type=Path)
    sym.add_argument("train", type=Path)
    sym.add_argument("--out", type=Path, required=True)
    sym.add_argument("--calibration", type=Path, help="Fitted two-mode parameters for the original graph.")
    args = parser.parse_args(argv)
    if args.command == "compact":
        from .compact import compact_export
        print(json.dumps(compact_export(read(args.model), args.out)))
    elif args.command == "symmetry":
        from .symmetry_audit import audit_symmetry
        parameters = read(args.calibration) if args.calibration else None
        write(args.out, audit_symmetry(read(args.model), Trace.read(args.train),
                                       calibration=parameters))
    elif args.command == "prepare":
        prepare(args.files, args.out)
    elif args.command == "sweep":
        from .sweep import run
        try:
            plan = json.loads(args.plan.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
            run(args.train, plan, args.out, args.workers)
            results = read(args.out / "summary.json")["methods"]
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            sweep.error(str(exc))
        if args.require_zero_x and (not results or any(
                row["x_status"] != "zero_on_measured_cv" for row in results)):
            sweep.exit(1, "X constraint not met by all methods on measured validation groups.\n")
    elif args.command == "fit":
        d = Trace.read(args.train)
        cfg = read(args.config) if args.config else {}
        if args.iterations is not None:
            cfg["iterations"] = args.iterations
        args.out.mkdir(parents=True, exist_ok=False)
        model, archive = fit(d, **cfg, verbose=True)
        write(args.out/"model.json", model)
        write(args.out/"archive.json", archive)
        write(args.out/"training_replay.json", replay(model,d))
        export(model, args.out/"export")
    elif args.command == "audit":
        from .physics import predict, recursive_predictions
        from .audit import compare_x
        baseline, candidate, d = read(args.baseline), read(args.candidate), Trace.read(args.test)
        for model in (baseline, candidate):
            if model['inputs'] != d.names or model['channels'] != d.channels:
                audit.error('Input or output schema mismatch')
        report = {}
        for name, score in [('one_step', lambda model: predict(model, d.X)),
                            ('feedback', lambda model: recursive_predictions(model, d))]:
            report[name] = compare_x(d.y, score(baseline), score(candidate), d.channels, d.group)
        failed = any(r['x_errors'] for r in report.values())
        report['x_status'] = 'nonzero' if failed else 'zero_on_supplied_traces'
        if args.out:
            write(args.out, report)
        print(json.dumps(report, indent=2))
        if args.require_zero_x and failed:
            audit.exit(1, "Candidate failed the X constraint. See per-channel counts.\n")
    elif args.command == "evaluate":
        model, d = read(args.model), Trace.read(args.test)
        if args.recursive:
            result = recursive_replay(model, d)
        else:
            result = replay(model, d)
        result['mode'] = 'state-feedback' if args.recursive else 'one-step'
        if args.out:
            write(args.out, result)
        print(json.dumps(result, indent=2))
    else:
        export(read(args.model), args.out)


if __name__ == "__main__":
    main()
