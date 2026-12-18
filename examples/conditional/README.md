# Experimental packed VSC review

The exporter creates a standalone C99 file for a synchronous four-stage, six-switch bridge with a matching two-mode calibration. It keeps the original compact `step` function and adds `run_packed`. The packed path is optional. It does not change the desktop model or the package defaults.

## Build

Run these commands from the repository root after installing the package and NumPy. Choose a new output path. The exporter refuses to overwrite an existing file.

```sh
python -m examples.conditional_review desktop/models17/VSC.json desktop/vsc_calibration.json new.c
gcc -std=c99 -O2 -ffp-contract=off -mavx -mf16c -fPIC -shared new.c -o review.so -lm
```

Use an x86 processor and operating system with AVX and F16C support. The generated kernel uses hardware half conversion without runtime instruction dispatch. Avoid fast-math, flush-to-zero modes and arithmetic reassociation. Check that your histories use the calibration units, sampling interval and channel order before calling C. The exporter checks the graph against the supplied calibration. It cannot verify sampling intervals from a buffer without timestamps.

## Pack one trajectory

Pass one contiguous trajectory per call and use a separate output buffer. For an `n` by 67 NumPy binary64 input matrix `x` in the graph's exact column order, prepare native-endian, C-contiguous arrays as follows.

```python
import numpy as np

if x.ndim != 2 or not len(x) or x.shape[1] != 67 or x.dtype != np.float64:
    raise ValueError("Expected an n by 67 binary64 matrix")
if not np.isfinite(x).all() or np.max(np.abs(x[:, 18:66])) >= 65504:
    raise ValueError("Expected finite values away from half overflow")
electrical = np.ascontiguousarray(x[:, 18:66], dtype=np.float16).view(np.uint16)
auxiliary = np.ascontiguousarray(x[:, [*range(18), 66]])
states = np.empty((len(x), 6), dtype=np.int8)
```

The electrical buffer contains 48 binary16 words per row across the three measured lags. The auxiliary buffer contains 19 doubles per row in order, with six present gates, six previous gates, six previous states and one nonnegative forward drop. Gates must be binary. State codes 0, 1 and 2 denote off, diode and transistor. Supplying the original double histories to the review path would invalidate the storage experiment.

```c
int run_packed(const uint16_t *elec, const double *aux, signed char *out,
               int n, int feedback, int kind, review_log *audit);
```

Set `feedback=0` to take the supplied previous state on each row. Set `feedback=1` to initialize from the first row and use the last returned state afterwards. In feedback mode use valid placeholders in the later state slots. Every supplied slot is checked before replacement. The caller owns all buffers and must provide their full lengths. Pass `NULL` for the optional audit or allocate one `review_log` per row using the declaration in the generated source. A zero return means success, −1 means invalid arguments and a positive return identifies the first failing row counted from one. Discard that row and all later output.

## Review modes

| kind | Candidate patterns | Decision |
|---|---|---|
| 0 | None | Direct packed prediction |
| 1 | Two-cycle | Projection and balanced-line votes agree |
| 2 | Two-cycle and three-cycle | Projection and balanced-line votes agree |
| 3 | Two-cycle and three-cycle | Projection only |
| 4 | Two-cycle | Projection only |

For nonzero states A and C with A different from C, the two-cycle is A, 0, A, 0 and the three-cycle is A, 0, C, A. Candidates are per switch. The solver checks the two most recent histories against the binary16 rounding intervals, branch lines, current balance and previous state. The third lag remains in the graph as measured. The constrained reconstruction must lie strictly inside each original rounding interval. The balanced-line estimate is a separate vote. Invalid geometry, ambiguous branch assignment, projection failure and required vote disagreement keep the corresponding original prediction. A review accepts only a different nonzero state. The audit fields `gate2`, `gate3`, `accepted` and `disagreement` are bit masks with bit zero for the first output.

These checks establish arithmetic consistency for the supplied history. They do not certify the physical state or an improvement in prediction accuracy. State feedback here uses recorded electrical histories throughout.

## Verification

```sh
python -m unittest discover -s tests -p test_conditional_review.py -v
```

The native test compiles the generated file when x86 GCC is available and runs it when NumPy reports AVX and F16C. It checks synthetic trial patterns against the Python graph, feedback, a feasible projection, contradictory memory and invalid inputs.
