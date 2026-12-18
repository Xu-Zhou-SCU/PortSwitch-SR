"""Causal raw-to-history adapter for a converter with any number of ports."""
import csv
from pathlib import Path
import re
import numpy as np


def prepare(files, out):
    """Import one ordered raw trajectory per file, all in one split and time step."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    files = [Path(p).resolve() for p in files]
    if not files or len(files) != len(set(files)):
        raise ValueError("Supply each trajectory once")
    reference, traces, dt = None, [], None
    for group, path in enumerate(files):
        with path.open(encoding="utf-8-sig",newline="") as f:
            header = next(csv.reader(f), None)
            if not header:
                raise ValueError(f"{path}: expected a CSV header")
            values = np.loadtxt(f,delimiter=",",ndmin=2,comments=None)
        if (len(set(header)) != len(header) or values.shape[1] != len(header)
                or not np.isfinite(values).all() or len(values)<4):
            raise ValueError(f"{path}: check headers, length and numeric values")
        if reference is not None and set(header) != reference:
            raise ValueError("All trajectories need the same channel names")
        reference = set(header)
        columns = dict(zip(header,values.T))
        indices = sorted(int(s[1:]) for s in header if re.fullmatch(r"S[1-9]\d*",s))
        if not indices or indices != list(range(1,len(indices)+1)):
            raise ValueError("Expected consecutive S1 through SJ")
        channels = [f"S{j}" for j in indices]
        ports = [f"{prefix}{j}" for prefix in ("vce","ice") for j in indices]
        ports += sorted(s for s in header if re.fullmatch(r"io\d*",s))
        gates = [f"G{j}" for j in indices if f"G{j}" in columns]
        if set(header) != set(channels+ports+gates+["time","vfvd"]):
            raise ValueError("Check raw CSV schema and capitalization")
        times = columns["time"]
        if dt is None:
            dt = times[1]-times[0]
        if dt <= 0 or not np.allclose(np.diff(times),dt,rtol=1e-7,atol=0):
            raise ValueError("Expected one positive uniform step size")
        vfvd = columns["vfvd"]
        if vfvd[0] < 0 or np.any(vfvd != vfvd[0]):
            raise ValueError("Expected a constant nonnegative device drop per trace")
        states = np.column_stack([columns[s] for s in channels])
        if not np.isin(states,[0,1,2]).all():
            raise ValueError("States must be 0 OFF, 1 diode, 2 IGBT")
        for j in indices:
            gate = columns.get(f"G{j}",np.zeros(len(values)))
            if not np.isin(gate, [0,1]).all() or np.any((gate==0)&(states[:,j-1]==2)):
                raise ValueError(f"Check gate availability, timing and polarity for S{j}")
        features = {g:columns[g][2:] for g in gates}
        features.update({g+"_prev":columns[g][1:-1] for g in gates})
        features.update({f"s{j}_prev":states[1:-1,j-1] for j in indices})
        for port in ports:
            features[port+"_prev"] = columns[port][1:-1]
            features[port+"_prev2"] = columns[port][:-2]
        features["vfvd"] = vfvd[2:]
        traces.append(dict(X=np.column_stack(list(features.values())),
                           y=np.array([0,-1,1],dtype=np.int8)[states[2:].astype(int)],
                           group=np.full(len(values)-2,group),time=times[2:]))
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez_compressed(f, names=list(features), channels=channels,
                            **{k:np.concatenate([trace[k] for trace in traces]) for k in traces[0]})
