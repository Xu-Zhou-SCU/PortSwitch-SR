"""Convert six-switch CloudPSS CSV traces to causal PortSwitch-SR arrays.

    python examples/prepare_vsc.py data/raw --out data/vsc --test-count 2
    python examples/prepare_vsc.py single.csv --vfvd 0.00005 --out data/single
    python examples/prepare_vsc.py archive --cumulative-upper --out data/archive

Directories are scanned for Vfvd=<number>.csv files. Files are independent
trajectories, sorted by numeric Vfvd. With --test-count N, the last N entire
trajectories form test.npz and the rest train.npz. Otherwise write all.npz.
This is a new evaluation protocol. It does not recover an original split.

Each signal uses two columns <signal>:0:x (time) and <signal>:0:y (value).
Expect G1..6, S1_TRUE..6, X1_TRUE..6, i_ce1..6, v1..6, i_o_14, i_o_36,
i_o_52 and Udc. Phase currents point from upper to lower device reference
as i_o = i_ce_upper - i_ce_lower. Device voltages and currents keep the
recorded signs. The first three time steps seed the electrical histories.
s*_prev is the preceding measured 0/1/2 state for one-step scoring. For
recursive evaluation initialize from the first s*_prev of EACH group,
then replace it with the model's previous output. Targets y use 0/-1/+1
for OFF/diode/IGBT. Input history uses 0/1/2 in the same order.

Use --cumulative-upper only when upper probes report successive bus
sums in the order 1, 3, 5. This option also checks all three bridge
voltage sums against Udc and phase currents against branch differences.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_trace(path, vfvd, group, *, cumulative_upper=False):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
        values = np.loadtxt(f, delimiter=",", ndmin=2, comments=None)
    if len(set(header)) != len(header) or values.shape[1] != len(header):
        raise ValueError(f"{path}: duplicate headers or wrong column count")
    if len(values) < 4 or not np.isfinite(values).all():
        raise ValueError(f"{path}: need at least four finite rows")

    columns = dict(zip(header, values.T))
    t = columns["G1:0:x"]
    dt = np.diff(t)
    if dt[0] <= 0 or not np.allclose(dt, dt[0], rtol=1e-7, atol=0):
        raise ValueError(f"{path}: expected a positive, constant time step")

    def signal(key):
        if not np.array_equal(columns[key + ":0:x"], t):
            raise ValueError(f"{path}: unsynchronized signal {key}")
        return columns[key + ":0:y"]

    switches = range(1, 7)
    states = np.column_stack([signal(f"S{j}_TRUE") for j in switches])
    binary = np.column_stack([signal(f"X{j}_TRUE") for j in switches])
    if not np.isin(states, [0, 1, 2]).all() or not np.array_equal(binary, states != 0):
        raise ValueError(f"{path}: invalid switch states or inconsistent X labels")

    gates = np.column_stack([signal(f"G{j}") for j in switches])
    if not np.isin(gates, [0, 1]).all():
        raise ValueError(f"{path}: gates must be binary")
    features = {f"G{j}": gates[3:, j-1] for j in switches}
    features.update({f"G{j}_prev": gates[2:-1, j-1] for j in switches})
    features.update({f"s{j}_prev": states[2:-1, j-1] for j in switches})
    ports = {f"vce{j}": signal(f"v{j}") for j in switches}
    ports.update({f"ice{j}": signal(f"i_ce{j}") for j in switches})
    if cumulative_upper:
        # Differencing must use the two original cumulative readings.
        first, second, third = (ports[f"ice{j}"] for j in (1, 3, 5))
        ports["ice3"], ports["ice5"] = second - first, third - second
    for up, low in ((1, 4), (3, 6), (5, 2)):
        io = signal(f"i_o_{up}{low}")
        if cumulative_upper:
            total = ports[f"vce{up}"] + ports[f"vce{low}"]
            if not np.allclose(total, signal("Udc"), rtol=0, atol=1e-11):
                raise ValueError(f"{path}: check phase {up}/{low} voltage sum")
        rtol, atol = (0., 1e-11) if cumulative_upper else (1e-6, 1e-8)
        if not np.allclose(io, ports[f"ice{up}"] - ports[f"ice{low}"], rtol=rtol, atol=atol):
            raise ValueError(f"{path}: check phase {up}/{low} current orientation")
        ports[f"io{up}{low}"] = io
    ports["udc"] = signal("Udc")
    for lag in (1, 2, 3):
        suffix = "_prev" if lag == 1 else f"_prev{lag}"
        for name, series in ports.items():
            features[name + suffix] = series[3-lag:-lag]
    features["vfvd"] = np.full(len(t)-3, vfvd)

    return dict(
        X=np.column_stack(list(features.values())),
        names=np.array(list(features)),
        channels=np.array([f"S{j}" for j in switches]),
        y=np.array([0, -1, 1], dtype=np.int8)[states[3:].astype(np.int8)],
        group=np.full(len(t)-3, group, np.int32),
        raw_index=np.arange(3, len(t), dtype=np.int32),
        time=t[3:],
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
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--test-count", type=int, default=0, help="number of final traces to hold out")
    parser.add_argument("--cumulative-upper", action="store_true",
                        help="Convert cumulative upper bus probes 1, 3, 5 to branch currents")
    parser.add_argument("--vfvd", type=float, help="override voltage drop for a single trace")
    args = parser.parse_args()
    paths = [q.resolve() for p in args.inputs for q in (p.glob("Vfvd=*.csv") if p.is_dir() else [p])]
    if not paths or len(set(paths)) != len(paths):
        parser.error("supply at least one CSV and use each file only once")
    if not 0 <= args.test_count < len(paths):
        parser.error("--test-count must leave at least one training trajectory")
    if args.vfvd is not None and len(paths) != 1:
        parser.error("--vfvd applies to one input file")
    items = []
    for path in paths:
        if args.vfvd is None and not path.stem.startswith("Vfvd="):
            parser.error(f"use Vfvd=<number>.csv or pass --vfvd for {path}")
        vfvd = args.vfvd if args.vfvd is not None else float(path.stem[5:])
        if not np.isfinite(vfvd) or vfvd < 0:
            parser.error("Vfvd must be finite and nonnegative")
        items.append((vfvd, path))
    args.out.mkdir(parents=True, exist_ok=True)
    n = len(items)-args.test_count
    splits = {"train": slice(0, n), "test": slice(n, None)} if args.test_count else {"all": slice(None)}
    if any((args.out / f"{name}.npz").exists() for name in splits):
        parser.error("output exists, choose a fresh directory")
    traces = []
    for group, (vfvd, path) in enumerate(sorted(items)):
        print(f"group {group}: {path.name}, Vfvd={vfvd:g}")
        traces.append(read_trace(path, vfvd, group, cumulative_upper=args.cumulative_upper))
    for name, subset in splits.items():
        save(args.out / f"{name}.npz", traces[subset])


if __name__ == "__main__":
    main()
