"""Prepare independent cell trajectories for PortSwitch-SR.

    python examples/prepare_cells.py raw --topology TNPC --test-vfvd 5e-6 --out data/tnpc
    python examples/prepare_cells.py trace.csv --topology NPC --vfvd 1e-4 --out data/one

Use one topology per invocation. A directory is scanned for files named
<prefix>-Vfvd=<number>.csv. The prefixes are THBC (or TNPC), NPC and ANPC.
To use a single arbitrarily named file, specify --vfvd. The optional holdout
selects entire files at the requested voltage drop. This is a new split.

Input signals have paired columns <signal>:0:x (time) and <signal>:0:y
(value). Required names are G1..Gm, io, Udcp1, Udcn1 and, for every group j,
vcej, icej, Sj_TRUE and Xj_TRUE. The branch voltages and currents are positive
in the IGBT direction. All measurements retain their original scale and sign.

The first time step provides initial conditions. At k=1 both measurement
history slots use k=0. Each s*_prev is the measured state at k-1 for
one-step evaluation. Recursive evaluation must initialize at the start
of each group and then feed back the predicted state. The state codes
are 0/1/2 for off/diode/IGBT in s*_prev and 0/-1/+1 in the targets y.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

# Only the CSV layout differs. NPC groups 5 and 6 are ungated diodes.
LAYOUT = {
    "TNPC": (("THBC", "TNPC"), 4, 4),
    "NPC": (("NPC",), 4, 6),
    "ANPC": (("ANPC",), 6, 6),
}


def read_trace(path, vfvd, group, topology):
    _, n_gates, n_switches = LAYOUT[topology]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
        data = np.loadtxt(stream, delimiter=",", ndmin=2, comments=None)
    if len(set(header)) != len(header) or data.shape[1] != len(header):
        raise ValueError(f"{path}: duplicate header or column count mismatch")
    if len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected at least two finite samples")
    columns = dict(zip(header, data.T))
    t = columns["G1:0:x"]
    steps = np.diff(t)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-7, atol=0):
        raise ValueError(f"{path}: expected a positive constant time step")

    def signal(key):
        if not np.array_equal(columns[f"{key}:0:x"], t):
            raise ValueError(f"{path}: unsynchronized signal {key}")
        return columns[f"{key}:0:y"]

    switches = range(1, n_switches + 1)
    gates = {f"G{j}": signal(f"G{j}") for j in range(1, n_gates + 1)}
    s = np.column_stack([signal(f"S{j}_TRUE") for j in switches])
    x = np.column_stack([signal(f"X{j}_TRUE") for j in switches])
    if not np.isin(list(gates.values()), [0, 1]).all():
        raise ValueError(f"{path}: gates must be binary")
    if not np.isin(s, [0, 1, 2]).all() or not np.array_equal(x, s > 0):
        raise ValueError(f"{path}: invalid S labels or mismatched binary labels")
    if np.any(s[:, n_gates:] == 2):
        raise ValueError(f"{path}: IGBT state on a diode-only channel")
    sensors = ["io", "Udcp1", "Udcn1"]
    sensors += [f"{key}{j}" for key in ("vce", "ice") for j in switches]
    ports = {key: signal(key) for key in sensors}
    features = {key: v[1:] for key, v in gates.items()}
    features.update({key + "_prev": v[:-1] for key, v in gates.items()})
    features.update({key + "_prev": v[:-1] for key, v in ports.items()})
    features.update({key + "_prev2": np.r_[v[0], v[:-2]] for key, v in ports.items()})
    features.update({f"s{j}_prev": s[:-1, j-1] for j in switches})
    features["vfvd"] = np.full(len(t)-1, vfvd)
    return dict(
        X=np.column_stack(list(features.values())),
        names=np.array(list(features)),
        channels=np.array([f"S{j}" for j in switches]),
        group=np.full(len(t)-1, group, dtype=np.int32),
        time=t[1:],
        y=np.array([0, -1, 1], dtype=np.int8)[s[1:].astype(np.int8)],
    )


def save(path, traces):
    merged = {key: traces[0][key] if key in ("names", "channels")
              else np.concatenate([trace[key] for trace in traces]) for key in traces[0]}
    with path.open("xb") as stream:
        np.savez_compressed(stream, **merged)
    print(f"{path}: {len(merged['X'])} steps, {merged['y'].size} labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="CSV files or directories")
    parser.add_argument("--topology", choices=LAYOUT, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--test-vfvd", type=float, help="hold out all trajectories at this voltage drop")
    parser.add_argument("--vfvd", type=float, help="override voltage drop for one input file")
    args = parser.parse_args()
    prefixes = LAYOUT[args.topology][0]
    files = []
    for path in args.inputs:
        if path.is_dir():
            for prefix in prefixes:
                files.extend(path.glob(f"{prefix}-Vfvd=*.csv"))
        else:
            files.append(path)
    if not files or len({p.resolve() for p in files}) != len(files):
        parser.error("provide at least one matching CSV and use each file once")
    if args.vfvd is not None and len(files) != 1:
        parser.error("--vfvd applies to a single input file")
    items = []
    for path in files:
        vfvd = args.vfvd
        if vfvd is None:
            stem, delim, value = path.stem.partition("-Vfvd=")
            if not delim or stem not in prefixes:
                parser.error(f"{path}: expected a matching prefix and -Vfvd=<number>.csv")
            vfvd = float(value)
        if not np.isfinite(vfvd) or vfvd < 0:
            parser.error("Vfvd must be finite and nonnegative")
        items.append((vfvd, path))
    if args.test_vfvd is None:
        splits = {"all": []}
    else:
        n_test = sum(vf == args.test_vfvd for vf, _ in items)
        if not 0 < n_test < len(items):
            parser.error("--test-vfvd must leave at least one trajectory in each split")
        splits = {"train": [], "test": []}
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"{name}.npz").exists() for name in splits):
        parser.error("output exists, choose a fresh directory")
    for group, (vfvd, path) in enumerate(sorted(items)):
        name = "all" if args.test_vfvd is None else ("test" if vfvd == args.test_vfvd else "train")
        print(f"{name} group {group}: {path.name}, Vfvd={vfvd:g}")
        splits[name].append(read_trace(path, vfvd, group, args.topology))
    for name, traces in splits.items():
        save(args.out / f"{name}.npz", traces)


if __name__ == "__main__":
    main()
