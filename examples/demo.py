"""Generate a small artificial port trace for an installation check. No EMT claims."""
import argparse
from pathlib import Path
import numpy as np


def make(path, groups, seed):
    rng = np.random.default_rng(seed)
    rows, labels, ids = [], [], []
    for g in groups:
        old, u, i = 0, 0., 0.
        for k in range(512):
            u2, i2 = u, i
            u, i = rng.normal(size=2)
            gate = int(rng.random() > .5)
            y = 1 if gate and u > .01 else -1 if i < 0 else 0
            rows.append([gate, u, u2, i, i2, old, .01])
            ids.append(g)
            labels.append([y])
            old = 2 if y > 0 else -y
    with path.open("xb") as f:
        np.savez_compressed(f, X=rows, names=['G1','vce1_prev','vce1_prev2','ice1_prev',
                                             'ice1_prev2','s1_prev','vfvd'],
                            group=ids, y=labels, channels=['S1'])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=False)
    make(folder/"train.npz", [0,1], 17)
    make(folder/"test.npz", [2], 19)
