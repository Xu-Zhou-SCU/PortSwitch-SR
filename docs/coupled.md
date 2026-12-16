# Coupled ports with two active current modes

[`portswitch_sr.coupled`](../portswitch_sr/coupled.py) is an **optional experimental Python API**. It estimates a shared port law and two current modes from completed histories. At prediction time it performs two simultaneous voltage trials using scalar arithmetic. The default trainer leaves these trials disabled. [Run 13](run13.md) adds an opt-in search and portable graph export with a separate calibration protocol.

Use this branch when a single independent output current cannot describe the ports and the assumptions below are credible. The code imposes a specific physical structure, including current continuity at switching boundaries and the number of trial stages. These choices came from development work. The symbolic search has yet to discover or certify this structure independently.

## Quick start

Install the fitting dependency from the project root and run the synthetic checks.

```sh
python -m pip install ".[coupled]"
python -B -m unittest discover -s tests -p "test_coupled.py" -v
```

Inference with an already compiled model needs NumPy. Only fitting imports SciPy. The [synthetic calibration test](../tests/test_coupled.py) generates a small two-mode circuit, trains a model and checks recovery of its coefficients. The tests use no external records.

### Data layout

Each history is a mapping of real arrays with a common row count. Keep a fixed port order throughout a dataset. A row at time t predicts the conduction paths at t, before the new electrical solution is available.

| Keys | Shape | Contents |
|---|---|---|
| `g`, `gp` | rows × ports | Binary gate commands at t and t−1 |
| `v`, `i` | rows × ports | Completed device voltages and currents at t−1 |
| `v2`, `i2` | rows × ports | Completed device voltages and currents at t−2 |
| `dc`, `dc2` | rows × 1 | Common DC voltage at t−1 and t−2 |
| `vf` | rows × 1 | Known nonnegative forward-drop scale shared by the ports |

The time offsets count sampling steps. State arrays use 0 for OFF, 1 for diode conduction and 2 for controlled conduction. Convert any signed labels to this convention first. Binary conduction X is `state > 0`. The fit input `state` is the **previous** observed path aligned with `v` and `i`. The time vector is in seconds. Supply one group identifier per row, with a common time step and synchronized starts relative to zero.

### Replay a grouped development archive

The [evaluation example](../examples/evaluate_coupled.py) accepts a PortSwitch-SR development archive with an aligned `time` vector, integer group IDs, the two lags, gate values and forward-drop channel listed above. Supply at least two uninterrupted trajectories. Each fold must leave enough excitation to identify all three branch laws.

```sh
python examples/evaluate_coupled.py path/to/development.npz --out runs/coupled-check
```

Use a new output directory. The example stores the fitted model, audit and predictions separately for each excluded trajectory and writes `report.json` with per-channel counts and file hashes. It checks temporal alignment and returns a nonzero exit status if either replay mode makes a binary error. Inspect the path error counts separately.

### Fit, inspect and predict

The example assumes separate training groups and one contiguous evaluation trace. Keep both lags inside each group when constructing history. Split by entire trajectories before calling the fitter.

```python
import json
from portswitch_sr import coupled

model, audit = coupled.fit(train_history, train_previous, train_time, train_groups)
print(audit["voltage_rank"], audit["current_rank"], audit["calibration_rms"])
print(audit["branch_abs_error"], audit["frequency_bins"])
print(model["current_constraints"])

# Store and restore trusted coefficients using ordinary JSON.
model = json.loads(json.dumps(model, allow_nan=False))
older = coupled.reconstruct_older(model, eval_history)
one_step, trials = coupled.predict(
    model, eval_history, eval_previous, older, trace=True
)
feedback = coupled.feedback(
    model, eval_history, eval_previous[0], older[0], max_passes=40
)
binary = feedback > 0
```

`compile_model(audit["calibrated_parameters"])` reconstructs the portable coefficients. The scalar implementation uses local conductance tables derived from physical parameters. They contain no observed output labels. Use only trusted model dictionaries produced by the compiler.

`predict` treats rows independently. With `trace=True` it also returns both trial voltage arrays. `reconstruct_older` chooses the closest branch law on the t−2 history. At an exact tie it takes the lowest state code. Use recorded previous states when available for single-step diagnostics.

`feedback` accepts two initial vectors and a single uninterrupted trajectory. Call it separately for each trajectory. It iterates a causal recurrence in parallel until states stop changing. A pass limit is optional. The example limit raises an exception on nonconvergence. A worst-case trace can require as many passes as its length plus one. The electrical histories remain recorded inputs during state feedback.

For online use, construct a scalar function once. Pass flat port sequences, three scalar amplitudes and the two most recent state vectors. Supply the next completed electrical history externally before the next call.

```python
step = coupled.make_step(model)
state = step(g, gp, v, i, v2, i2, dc, dc2, vf, previous, older)
older, previous = previous, state
```

## Reduction and assumptions

1. Fit one affine law per path, shared by all ports, `i_s = G_s v + B_s vf`. The coefficients for each path must be identifiable. The two conducting branches must have greater conductance than the positive OFF conductance. The boundary between path s and OFF is `vf (B_0 − B_s)/(G_s − G_0)`. The two intersections must bracket zero. The scale `vf` is an input, so an unknown absolute forward drop remains outside this fit.
2. Remove the fitted common DC component. Singular vectors give the residual voltage basis N and the current basis Q in voltage coordinates. The code finds connected components of the projector `N Nᵀ`, independent of the order or orientation of its basis vectors. It accepts disjoint rank-one supports of up to eight ports each and exactly two independent current modes. Local directions form A. The rows of `W = Aᵀ N Q` map modal currents to local coordinates. Columns in `current_constraints` span the null space of `Wᵀ`.
3. The first second in each training trajectory supplies the dominant frequency and plane orientation. The initial 50 ms provide switched observations for fitting a shared time coefficient h and damping R with a sinusoidal source. Regular sampling, a common start phase and sufficient excitation matter. The quantity `dt/(2h)` is a modal parameter whose interpretation depends on normalization.
4. For one local direction a, compute `d = 1 / Σ(a_j² G_sj)`. For each local combination of states, store d and the two coefficients of the voltage offset from the bus and forward drop. Storage grows with the sum of `3^block_size`, so the compiler bounds each block. It never builds a global state-label table.
5. For each local direction with current weights `(r, s)`, add `h d (r², r s, s²)` to the three independent coefficients of a symmetric two-mode system initialized at `(1+hR, 0, 1+hR)`. A scalar determinant and products recover each half step. The historical source estimate uses the same coefficients and the fitted rotation. The inference path performs no matrix inversion or linear algebra solver calls.
6. At a gate edge initialize the candidate as twice the new gate, otherwise use the previous path. Apply two synchronized trials. Below the lower voltage boundary select diode conduction. Above the upper boundary with an enabled gate select controlled conduction. In all remaining cases select OFF. Both stages update every port from the same stage inputs.

## Checks and limits

The API rejects unsupported ranks and voltage supports, inconsistent rotation geometry, invalid conductance order, invalid input shapes, nonfinite signals and malformed gate or state codes. Fitting checks sampling intervals, excitation and local identifiability. Failures raise exceptions. The caller decides how to handle an unsupported case. Approximate rank and support tests use a default tolerance of 1e−8. Noise can move a dataset across that threshold.

Check the inferred supports, current constraints, per-path residuals, frequency bins, calibration residual and both trial margins on new operating conditions. Passing structural checks alone gives no error bound. Estimated modal coefficients can change with the network. A small calibration residual on the initial interval gives limited evidence about later disturbances.

On the five previously explored storage-VSC development groups, the optional branch reproduced all binary decisions over 989,910 port labels. It still made 10 path errors in single-step replay and 15 with state feedback. Reordering the ports and refitting preserved the predictions. The 15 binary corrections relative to direct gating came from repetitions of one event in a single group. These trajectories informed the method design.

Changing only the fitted time coefficient h on those same development groups illustrates the sensitivity. Both replay modes gave the same X counts. Fixes and new errors compare each candidate with direct gate projection.

| Time coefficient | X errors | Fixed | Newly wrong | Single-step path errors | Feedback path errors |
|---|---:|---:|---:|---:|---:|
| Fitted h | 0 | 15 | 0 | 10 | 15 |
| h reduced by 0.1% | 18 | 0 | 3 | 33 | 48 |
| h increased by 0.1% | 15 | 15 | 15 | 25 | 30 |

The smaller value retained all 15 false turn-ons and added three false turn-offs. The larger value corrected the 15 false turn-ons but introduced 15 false turn-offs in another trajectory. The aggregate error count masks this change in location and direction.

Independent transfer, closed-loop electrical simulation, robustness to measurement noise and drift, deployment precision, real-time speed and broader structure discovery remain open. The synthetic checks cover the stated algebra and interface. They cannot establish accuracy on a new converter.
