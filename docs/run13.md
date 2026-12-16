# Run 13 · Commutation and coupled voltage trials

**The zero-X requirement still fails.** The primary grouped development search corrected 5 NPC and 15 storage VSC labels without breaking any of the 58 previously clean group-channel pairs. All three remaining development errors occurred at the same current disturbance. The VSC graph then failed both frozen historical evaluations. No candidate replaced a retained model.

## Whole-trajectory development validation

Each row reports one seed. TNPC and NPC used seeds 97 and 211 on the same labels. Both gave the same binary predictions. ANPC and VSC used 97. The control was the [run 12](run12.md) primary combination. Each validation trajectory was excluded from fitting. Earlier development results helped design the hypotheses, so these folds cannot establish independent generalization.

| Case | Labels | Control | New | False ON | False OFF | Fixed | Newly wrong | Prior clean group-channel pairs kept |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| TNPC | 480,000 | 2 | 2 | 2 | 0 | 0 | 0 | 6 / 6 |
| NPC | 239,988 | 6 | 1 | 1 | 0 | 5 | 0 | 11 / 11 |
| ANPC | 48,000 | 0 | 0 | 0 | 0 | 0 | 0 | 12 / 12 |
| Storage VSC | 989,910 | 15 | 0 | 0 | 0 | 15 | 0 | 29 / 29 |

Single-step and state-feedback X predictions agreed at every position for the primary combination. TNPC S errors were 2,005 and 1,008 per seed. NPC had 93 and 97. ANPC had 33. VSC had 10 in single-step and 15 with feedback. Electrical histories remained recorded inputs throughout.

| Case | Validation group | X errors in device order | Fixed | Newly wrong |
|---|---|---|---:|---:|
| TNPC | 0 | 0, 0, 0, 0 | 0 | 0 |
| TNPC | 2 | 0, 0, 1, 1 | 0 | 0 |
| NPC | 0 | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| NPC | 2 | 0, 0, 0, 0, 0, 1 | 5 | 0 |
| ANPC | 0 and 2, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 0 through 3, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 4 | 0, 0, 0, 0, 0, 0 | 15 | 0 |

The remaining TNPC and NPC false ON labels coincide at 100 ms under unchanged gate commands. Rebuilding the cell inputs and labels from the source recordings reproduced their alignment. No separately recorded command was identified that would signal the disturbance before the solve. Time, sample index, group and present-step electrical solutions are excluded from the rules.

## What the trainer now searches

All three extensions default to off. The same switches work through `fit` and `sweep`. The input schema, measured identities and checks determine applicability.

**Return commutation.** [The series trial](../portswitch_sr/series_trial.py) searches for a unique return path using Kirchhoff current and voltage balances. At a gate exchange it examines a driven path j that remains enabled and a return path l that has just left strong reverse conduction. For completed samples 1 and 2 it tests

~~~text
Q  = u_j1 + u_j2 + u_l2
V* = R_j Q / (R_j + R_l)
~~~

The ON resistances come from strong-current records in the fitting window and are checked on validation records. A strictly positive V* below the forward drop proposes OFF. Q combines different instants and is a hypothesis about commutation. Only the same-step identities are circuit equalities. The `x_series_trial="project"` fit that removed the five repeated NPC errors had 45 fit and 9 check events, **none directly OFF**. The `supported` alternative requires at least the configured fit support and one check event in the deadband. It abstained. Reducing the fitted divider by 10% in a separate development diagnostic introduced two errors. The Boolean NPC comparison improved from 11 to 6 errors with projection.

**Redundant port current.** [The reconstruction check](../portswitch_sr/reconstruct.py) uses `x_reconstruct=true`. It identifies a short signed current sum on both history lags. Strong positive branch currents can be recomputed from the measured voltage, known drop and fitted conductance. Other currents remain measured. The original and reconstructed scaled-current expressions must agree on conduction. The edit is rejected if it breaks a correct internal label. With four significant digits in the electrical histories the revised cell rules reproduced the original full-precision X and S decisions. With the series trial alone, NPC had one extra error and TNPC two. The VSC graph incurred one extra false OFF at four digits. Binary32 storage and six significant digits preserved nominal X counts. Arithmetic remained binary64.

**Coupled voltage trials.** [The graph compiler](../portswitch_sr/modal.py) searches a physics-defined family with one, two or three synchronized voltage trials when `x_coupled="search"`. The [two-mode structure](coupled.md), continuity prior and update equations are supplied. The fitter identifies the port laws, subspaces and dynamics. It uses a contiguous calibration prefix of each training trajectory, 80% here, with the remaining suffix for internal checking. The ordinary symbolic trees retain their original blocked fitting windows. The shared graph requires synchronized timestamps for calibration and previous path states. Inference has no time input. Missing structural support or unsuccessful calibration retains the tree and records the reason in the archive.

Any fit or check X error in either replay mode disqualifies the graph. Single-step failures may skip feedback. Among exact alternatives the selector minimizes the worse S count, then total S errors, then node count. An empty qualifying set leaves the baseline unapproved. All five VSC folds selected two trials. Restricting the search to one left the baseline at 15 errors. The optional [rotation recalibration](rotation.md) had one error on these folds, repairing 15 and introducing one. The separate full-trajectory calibration study in that document uses different fitting windows.

## Frozen storage VSC evaluation

After zero development X errors in both grouped and full-development checks, one seed-97 graph was frozen before scoring. The same graph was evaluated once per historical collection. These recordings had already been used to evaluate earlier models. The comparator is the retained VSC model. No threshold, coefficient or search choice was adjusted on these scores.

| Collection | Mode | Labels | Prior X | X | False ON | False OFF | Fixed | Newly wrong | S errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical holdout | Single-step | 395,964 | 26 | 12 | 4 | 8 | 22 | 8 | 18 |
| Historical holdout | Feedback | 395,964 | 26 | 12 | 4 | 8 | 22 | 8 | 24 |
| Historical transfer | Single-step | 899,910 | 838 | 840 | 836 | 4 | 2 | 4 | 20,675 |
| Historical transfer | Feedback | 899,910 | 838 | 842 | 837 | 5 | 1 | 5 | 20,951 |

The new holdout errors broke four previously clean group-channel pairs. The transfer collection has distinct gate sequences at the same 50 μs interval. The [dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) exposes both modes by group and device. The historical TNPC, NPC and ANPC retained-model replays still had 15/240,000, 11/119,994 and 0/24,000 errors. Retained NPC transfer from 10 to 5 μs still had 3,450/719,982. The new cell candidates did not use those holdouts or transfer labels. The paper split, independent excitations, closed-loop RMSE and simulator speed remain unverified.

## Reproduction and compatibility

Follow the [trace preparation instructions](../README.md#fit-from-measured-traces). Keep test archives separate. For coupled search supply the additional `time` vector in seconds and the aligned [history channels](coupled.md). Never store a missing time vector as an object array. Omit it for ordinary untimed traces. Install the optional fitting dependencies as needed.

~~~bash
python -m pip install ".[search,coupled]"
python -m portswitch_sr sweep data/npc/train.npz --plan examples/trial_npc.json --workers 6 --out runs/npc-r13 --require-zero-x
python -m portswitch_sr sweep data/vsc/train.npz --plan examples/trial_vsc.json --workers 5 --out runs/vsc-r13 --require-zero-x
~~~

The other four plans cover [TNPC](../examples/trial_tnpc.json), [ANPC](../examples/trial_anpc.json), [Boolean NPC](../examples/trial_npc_boolean.json) and [Boolean TNPC](../examples/trial_tnpc_boolean.json). There were 74 trials. Strict mode returns nonzero when any measured method fails X, including controls. A successful process exit alone does not establish coverage.

Independent expression trees use `portswitch-sr/1`. Shared graphs use `portswitch-sr/2` with ordered bindings, a positive reciprocal and conditional selection. Reference only earlier bindings and input columns. Graph complexity counts distinct scalar nodes. The tree depth budget still applies to ordinary symbolic rules. The physical graph has a separate stage budget. Do not splice its channels with the tree-only protection command. The graph takes the last path state from the host and reconstructs the older state from the second electrical history. Separate two-state feedback agreed on these VSC folds. The eight primary PySR and five VSC fold models matched Python, C99, C++11 and Fortran exports on 2,429,886 labels counting repeated seeds. Recorded-data agreement does not measure online performance.
