"""Generate an experimental packed C99 kernel for a four-stage VSC model.

From the repository root, run

    python -m examples.conditional_review desktop/models17/VSC.json \
        desktop/vsc_calibration.json new.c

Use a compiler and CPU with AVX and F16C. For example, compile with
gcc -std=c99 -O2 -ffp-contract=off -mavx -mf16c -c new.c

The optional review uses the two most recent electrical histories.
See examples/conditional/README.md for the row layout and return codes.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from examples.phase_review import profile as phase_profile
from portswitch_sr.compact import _kernel
from portswitch_sr.modal_orientation import reorient_modal
from portswitch_sr.simplify import simplify


_TEMPLATES = Path(__file__).with_name("conditional")
_STEP = "int step(const double *x, int *s) {"
_TRIAL = "static int trial(const double *x, int *s, unsigned *outmask) {"


def capture(src, d):
    """Instrument the non-fixed-point path of the compact exporter.

    Match each of the four state expressions by its own gate, without
    relying on DAG node numbers. Bits j, j+6 and j+12 represent candidate
    sequences (A, 0, C) ending with A=C, A=1!=C and A=2!=C respectively.
    The last stage determines whether a candidate is reviewed.
    """
    if src.count(_STEP) != 1 or src.count("int resistance(") != 1:
        raise ValueError("Expected one compact step and resistance function")
    body = src[src.index(_STEP):src.index("int resistance(")].strip()
    if body.count("} else {") != 1 or d.model["stages"] != 4:
        raise ValueError("Expected a four-stage compact fixed-point branch")
    body = body.replace(_STEP, _TRIAL)
    path = body.index("} else {")
    end = body.index("\n    }", path)
    gates = {
        name: int(slot)
        for name, slot in re.findall(
            r"const double (v\d+) = \(x\[(\d+)\] \* \(2\.0\)\);", body
        )
        if int(slot) in d.gates
    }
    if sorted(gates.values()) != d.gates:
        raise ValueError("Missing or duplicated current gate in compact output")

    terms = [[] for _ in d.gates]
    for line in body.splitlines():
        match = re.fullmatch(
            r"\s*const double (v\d+) = .+\? \(1\.0\) : .+\? (v\d+) : \(0\.0\)\)\);",
            line,
        )
        if match:
            name, gate = match.groups()
            if gate not in gates:
                raise ValueError("Unrecognized state expression in compact output")
            terms[d.gates.index(gates[gate])].append(name)

    statements = ["        unsigned pending=0;"]
    for i, stages in enumerate(terms):
        if len(stages) != 4 or f"s[{i}] = (int){stages[-1]};" not in body:
            raise ValueError("Could not identify four trial states per gate")
        a, b, c = ("b" + name[1:] for name in stages[:3])
        if any(f"const int {v} =" not in body[path:end] for v in (a, b, c)):
            raise ValueError("Expected trial states inside the non-fixed-point path")
        statements.append(
            f"        if (({a}!=0) & ({b}==0) & ({c}!=0)) "
            f"pending |= 1u << ({i}+6*(({a}=={c})?0:{a}));"
        )
    statements.append("        *outmask=pending;")
    return body[:end] + "\n" + "\n".join(statements) + body[end:] + "\n"


def _layout(model, calibration):
    if not isinstance(model, dict) or type(model.get("stages")) is not int or model["stages"] != 4:
        raise ValueError("Expected exactly four synchronous stages")
    codes = model.get("state_codes")
    if codes != dict(off=0, diode=1, igbt=2) or any(type(i) is not int for i in codes.values()):
        raise ValueError("Expected integer state codes 0, 1 and 2")
    try:
        reorient_modal(model, calibration, [1, 2, 3, 4, 5, 6])
        d = phase_profile(model["inputs"], model["channels"], calibration)
    except (KeyError, IndexError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid model or calibration") from exc

    d.model = model
    d.el = [j for lines, i, v, u in d.blocks for j in lines + i + v + [u]]
    expected = [f"G{i}{lag}" for lag in ("", "_prev") for i in range(1, 7)]
    if (len(d.names) != 67 or d.names[:12] != expected or d.gates != list(range(12))
            or d.slots != list(range(12, 18)) or sorted(d.el) != list(range(18, 66))
            or d.vf != 66):
        raise ValueError("Expected 12 gates, 6 previous states, 48 histories and one drop")
    d.gates = d.gates[:6]
    return d


def profile(d):
    """Emit constants in pair order, with only the first two lags reviewed."""
    if not np.isfinite([d.g, d.b]).all() or not (d.g > 0).all():
        raise ValueError("Expected finite offsets and positive conductances")

    def vals(items):
        return "{" + ",".join(map(str, items)) + "}"

    slots = [vals([u] + lines + i + v) for lines, i, v, u in d.blocks[:2]]
    states = np.asarray(d.slots)[d.pairs.ravel()]
    return "\n".join([
        "static const int where_slot[2][16]=" + vals(slots) + ";",
        "static const int state_slot[6]=" + vals(states) + ";",
        f"static const int drop_slot={d.vf};",
        "static const double slope[3]=" + vals(map(float, d.g)) + ";",
        "static const double offsets[3]=" + vals(map(float, d.b)) + ";",
    ])


def source(model, calibration):
    """Generate a self-contained translation unit. No measured data is read."""
    d = _layout(model, calibration)
    compact = _kernel(simplify(model))[0]
    return "\n".join([
        compact, capture(compact, d), profile(d),
        (_TEMPLATES / "review.c").read_text(encoding="ascii"),
        (_TEMPLATES / "packed.c").read_text(encoding="ascii"),
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export a packed VSC review kernel")
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        code = source(json.loads(args.model.read_bytes()), json.loads(args.calibration.read_bytes()))
        with args.output.open("x", encoding="ascii", newline="\n") as dst:
            dst.write(code)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
