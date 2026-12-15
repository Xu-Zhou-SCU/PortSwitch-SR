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
    check = commands.add_parser("evaluate", help="Replay a saved model with its exact input schema.")
    check.add_argument("model", type=Path)
    check.add_argument("test", type=Path)
    check.add_argument("--recursive", action="store_true", help="Feed back predicted path states")
    check.add_argument("--out", type=Path)
    generate = commands.add_parser("export")
    generate.add_argument("model", type=Path)
    generate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.files, args.out)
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
