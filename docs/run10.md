# Run 10 · Commutation and reverse-current decay

**Three topologies still fail the zero-X criterion.** TNPC has two false ON labels at one instant. NPC has 22 errors and storage VSC has 15. ANPC remains error-free on the measured trajectories. We kept the published models unchanged and evaluated the new candidates only on development data.

## Grouped development results

The control is the [run 09](run09.md) combination. Each comparison pairs identical seeds, withheld trajectories, rows and devices. One-step replay and state feedback agreed on every binary count shown. The cell experiments hold out one voltage-drop setting at a time. Gate commands recur across settings and the same development groups informed the design. Separate seeds and repeated replays use the same labels.

| Case | Labels per seed | Control | Band and decay | With boundaries | False ON | False OFF | Fixed | Newly wrong | Previously clean group-channel pairs kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TNPC | 480,000 | 10 | 4 | 2 | 2 | 0 | 8 | 0 | 2 / 2 |
| NPC | 239,988 | 27 | 25 | 22 | 16 | 6 | 5 | 0 | 5 / 5 |
| ANPC | 48,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 / 12 |
| Storage VSC | 989,910 | 15 | — | 15 | 15 | 0 | 0 | 0 | 29 / 29 |

The VSC plan omitted the intermediate combination. A dash indicates an unmeasured check. The [progress page](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) links the last four rounds to their per-seed, per-device and per-group counts.

| Case | Validation group | X errors in device order | Fixed | Newly wrong |
|---|---|---|---:|---:|
| TNPC | 0 | 0, 0, 0, 0 | 4 | 0 |
| TNPC | 2 | 0, 0, 1, 1 | 4 | 0 |
| NPC | 0 | 0, 0, 0, 0, 0, 2 | 4 | 0 |
| NPC | 2 | 1, 1, 4, 0, 6, 8 | 1 | 0 |
| ANPC | 0 and 2, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 0 through 3, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 4 | 0, 0, 0, 0, 0, 15 | 0 | 0 |

The six batches comprised 24 PySR trials and 80 Boolean trials. In the primary PySR runs, seeds 97 and 211 gave identical X counts but different path errors. TNPC had 2,005 and 1,008 S errors respectively, NPC 114 and 118. ANPC and VSC used seed 97. Their one-step and feedback S errors were 33 and 33 for ANPC, 480 and 483 for VSC. S cannot compensate for an X error.

## Shared candidates

The [implementation](../portswitch_sr/commutation.py) is opt-in. It operates on the selected binary expressions before conduction-path projection. It needs a positive current deadband, forward-drop input and previous gate values. The fit and internal validation windows use only the training side of each fold. Any change that damages a correct internal X label is discarded. All interval and decay thresholds are fitted offline. The exported comparisons use multiplication instead of division.

### Falling gates

During a falling edge with some gate still active, consider undriven devices. For each declared split-link voltage U, test whether the magnitude of the previous output current divided by U minus the forward drop lies in a single ON interval. The exact ratio is `abs(i_prev) / (U_prev − vfvd)`. Require a positive denominator and a single identifiable output current. With `x_band="drop"`, both sides of the ON interval must contain OFF examples. Each of the three regions requires at least `x_support` fit rows, here 12. The nearest opposing observations define each midpoint. Require both classes and perfect agreement on internal validation. Prefer the largest minimum relative separation for a given gate and device. Conflicting simultaneous decisions retain the original expression.

The interval fixed four TNPC errors and two NPC errors per seed. One TNPC interval had 109 ON examples, 88 OFF below and 203 OFF above, with 28 ON and 62 OFF in the internal check. Using `x_band="raw"` omits the drop. This alternative fixed only two TNPC errors in the Boolean experiment.

### Reverse-current decay

When gates hold and at least one is enabled, consider undriven devices with two consecutive reverse currents outside the deadband, positive current increment and reverse voltage beyond the forward drop. Pool the normalized one-step forecasts across eligible devices in the training fold.

* The current score is `(i_prev + Δi) / Δi`.
* The voltage score is `(v_prev + Δv + vfvd) / Δv`, with Δv positive.
* In each fit require `0 < L < H`, where L is the largest ON score and H the smallest OFF score. Use the harmonic midpoint `2 L H / (L + H)`. A lower score predicts conduction. Both classes must be supported and the internal check must be error-free.

With `x_decay="agreement"`, both tests must apply and agree to change X. The two measurements are related by device physics and do not constitute independent evidence. This recovered two TNPC labels. The current-only arithmetic midpoint introduced one false ON in the TNPC Boolean run and was rejected. The geometric and harmonic alternatives remain available for sensitivity tests.

### Boundary conditions

With `x_boundary=true`, the search also tests the following physical assumptions.

* An enabled ideal device pair with zero forward drop conducts. This extrapolation requires enabled conducting samples in the training and validation windows. The zero-drop subset itself can be absent. Its actual support is logged, including zero. The assumption depends on the simulator's zero-current convention.
* With unchanged gates and stable output-current sign, an undriven device whose previous and extrapolated voltages both exceed the drop can be blocked.
* During a change of active gate commands, weak port and device currents with positive voltage above the drop can indicate blocking on an undriven path.
* During a hold, reverse voltage beyond the drop can indicate continuing conduction. Require sustained reverse bias or a collapse of output current into the deadband, and either low output current or a nonincreasing device current.

The last three tests require a unique output current and direct internal support. The boundary tests fixed two more TNPC and three more NPC labels per seed. In a separate Boolean-only comparison, TNPC went from 1,158 to 2 errors, largely through ideal-limit extrapolation. NPC went from 32 to 27. These gains warrant tests on independent gate sequences.

## What remains unresolved

**TNPC.** Both remaining binary errors occurred as a pair of devices turned off together under unchanged gate commands. The output current collapsed while the measured DC rail voltages barely changed. Rebuilding both development trajectories from the original recordings reproduced all 35 input features, time indices and labels. The recorded inputs contain no separate pre-solve disturbance command. Inferring the event from its timestamp or sample number would violate the intended deployment protocol.

**Protection and refits.** In a separate experiment, selecting whole channels before appending the previous round's operators increased TNPC errors from 10 to 35 and NPC from 27 to 41. A tie on training X had discarded useful extrapolation rules. This broke one previously clean group-channel pair in each case. We rejected that selection strategy. Fitting the current combination on all development data and replaying the same data gave TNPC 0/480,000 and NPC 11/239,988, correcting 21 and 22 labels with zero newly wrong relative to the retained models. These are in-sample results.

**Storage VSC.** A separate diagnostic inferred coupled voltage and current subspaces from device histories without a manually supplied phase order or switch pairing. Two rounds of trial voltage calculations with a prescribed physical deadband recovered all 15 simultaneous turn-offs on development folds. Selecting among 68 candidates by training error and simplicity instead left all 15 errors. The training complement of the affected fold had no such turn-off examples. Perturbing the fitted inductance by −0.1% or +0.1% caused 15 or 18 X errors. This diagnostic carries extra coupled computation and remains outside the shared trainer.

**Storage precision.** Rounding the recorded electrical histories to binary32 before binary64 evaluation preserved all X and S predictions in the six development batches. We did not test binary32 arithmetic. Rounding those histories to six decimal significant digits increased TNPC errors from 2 to 6 per seed. All four additional misses were diode conduction on S4. Rounding to four significant digits raised the count to 44. Gate commands, states and forward drops retained their original values throughout.

**Verification.** The eight combined PySR fold models agreed exactly with their exported Python, C99, C++11 and Fortran implementations on 1,439,976 labels including repeated seeds. Only retained models were replayed on previous holdouts, giving TNPC 15/240,000, NPC 11/119,994, ANPC 0/24,000 and VSC 26/395,964 X errors. NPC transfer from 10 to 5 μs still had 3,450/719,982 errors and historical VSC transfer had 838/899,910. The original manuscript split remains unverified. Independent labeled excitation, closed-loop current RMSE and speed need separate measurements.

## Reproduce

Prepare your own aligned recordings using the [data guide](../README.md#fit-from-measured-traces). The study recordings are excluded. Install the optional PySR dependencies for the two primary plans. Use a fresh output directory for each invocation and keep all test files separate.

~~~bash
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/commutation_tnpc.json --workers 6 --out runs/commutation-tnpc --require-zero-x
python -m portswitch_sr sweep data/npc/train.npz --plan examples/commutation_npc.json --workers 6 --out runs/commutation-npc --require-zero-x
~~~

Other plans cover [TNPC Boolean](../examples/commutation_tnpc_boolean.json), [NPC Boolean](../examples/commutation_npc_boolean.json), [ANPC](../examples/commutation_anpc.json) and [storage VSC](../examples/commutation_vsc.json). Strict mode writes reports and returns status 1 if any method has a measured X error. Missing measurements cannot establish a pass.
