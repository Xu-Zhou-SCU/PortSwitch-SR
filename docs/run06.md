# Run 06 · Exact binary switching checks

The release criterion requires zero X errors on every device, trajectory and required replay. X means conducting, with both the diode and IGBT paths counted as ON. Any false ON or false OFF disqualifies a result. Unmeasured conditions remain open. The training program retains failed candidates for diagnosis. No model snapshot was replaced.

## Current snapshots

Repeated evaluation of the [retained models](../models) gave these integer counts. The NPC and TNPC candidates are from run 05. The other two snapshots are the original release versions.

| Case | Development X errors | Original holdout labels | False ON | False OFF | One-step X errors | Feedback X errors |
|---|---:|---:|---:|---:|---:|---:|
| TNPC | 21 | 240,000 | 4 | 11 | 15 | 15 |
| NPC | 33 | 119,994 | 3 | 8 | 11 | 11 |
| ANPC | 0 | 24,000 | 0 | 0 | 0 | 0 |
| Storage VSC | 15 | 395,964 | 26 | 0 | 26 | 26 |

The separate NPC transfer from 10 to 5 μs produced 228 false ON and 3,222 false OFF labels out of 719,982. These recorded operating points have already been examined. Both replay modes retain measured electrical histories. No independent new waveform or closed-loop solver result is claimed.

## Search experiments

In development, 55 of the 69 binary errors coincided with at least one gate transition. All four models used the same training code. The sweeps comprised 166 outer-fold trials across 11 batches and 8 additional full development refits. Each row below pairs a candidate with its own control, holding out entire development trajectories. The software compared every saved one-step prediction with a fresh model evaluation. Feedback and single-step X counts coincide for the rows shown. The [progress page](https://xu-zhou-scu.github.io/PortSwitch-SR/#search) lists all batches.

| Experiment | Scored labels per method | Control X errors | Fixed | Newly wrong | Remaining |
|---|---:|---:|---:|---:|---:|
| TNPC, static drop comparison | 480,000 | 42,368 | 19,959 | 0 | 22,409 |
| TNPC, limited extrapolation | 480,000 | 42,368 | 39,877 | 0 | 2,491 |
| NPC, limited extrapolation | 239,988 | 216 | 0 | 0 | 216 |
| ANPC, limited extrapolation | 48,000 | 0 | 0 | 0 | 0 |
| Storage VSC, static drop comparison | 989,910 | 15 | 0 | 0 | 15 |
| TNPC, PySR with limited extrapolation, edge sampling and penalty | 960,000 | 95,637 | 93,014 | 9 | 2,632 |
| NPC, PySR with edge sampling and penalty | 479,976 | 427 | 109 | 46 | 364 |

The last two rows count seeds 97 and 211 on the same trajectories. Each TNPC seed had 106 and 1,210 errors on the two respective folds for the combined method. The NPC counts were 99 and 83 for each seed. Each full-data combined refit gave six TNPC X errors and 52 NPC X errors on development trajectories. The group-wise failures preclude acceptance.

A separate experimental commutation estimate removed all 15 VSC development errors. After freezing its coefficients, it corrected 15 and introduced 17 errors on the original holdout. S errors fell from 378 to 365, but X errors rose from 26 to 28. The estimate was rejected and is outside the production search.

## Shared operator experiments

The [Boolean example](../examples/x_guard.json) reproduces the TNPC comparison settings with two trajectory groups. The [PySR example](../examples/x_evolution.json) adds two seeds. Supply the corresponding development traces separately. See [parallel search](parallel.md) for the data contract and CLI.

* `x_blocked` permits a separate search when all gates are disabled. A diode may still conduct. Local physical comparisons compete with current polarity, voltage polarity and constant predictions. On tied fit predictions the forward-drop test remains available even when the training voltage drop is zero.
* `x_limited` prefers a bounded extrapolation on ties. With completed samples u1 and u2, use d = u1 − u2 and estimate u1 + d if |d| ≤ |u1|, otherwise u1. The comparison is −estimate > vfvd + eps_u. This is a candidate with a validation veto. Gate blocking alone never sets the output. There is no channel, time or scenario lookup.
* `x_tail_steps` optionally searches one-sided thresholds. `x_support` requires at least two fit errors to be corrected. Both optional refinements protect the correct one-step fit and internal validation rows against new errors. They confer no such guarantee on omitted gap rows, feedback, or new trajectories. The archive records the base selection and subsequent edits separately.
* `edge_sampling` reserves up to half of each PySR class quota for gate changes. `diverse` filters duplicate truth tables before seeding PySR. `voltage_margin` subtracts the signed forward drop during interval fitting. `x_min_gain` controls the minimum net improvement for binary interval corrections. `regression_cost` weights newly wrong fit labels in that step. Neither changes the final zero-error criterion.

For the limited extrapolation comparison, exported Python, C99, C++11 and Fortran kernels matched the saved outer-fold predictions exactly on 719,988 NPC and TNPC labels. This verifies implementation consistency. Physical correctness is measured against the reference labels separately.

## Compare two frozen models

```bash
python -m portswitch_sr audit models/NPC/model.json models/run05/NPC/model.json data/npc/test.npz --out runs/x-comparison.json --require-zero-x
```

Use an existing parent directory and a new output file. The report gives the two replay modes, false ON and false OFF counts, corrected and newly wrong labels by device, group and device within group. With the strict flag an X error returns exit code 1 after the report is saved. Repeat for each required independent or transfer set. Only supplied traces are evaluated.
