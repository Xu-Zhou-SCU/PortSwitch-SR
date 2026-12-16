# Run 15 · Fixed voltage trials and a shared port disturbance

**X still fails the zero-error requirement.** The primary models retain three nominal false ON labels. On repeated precision and perturbation checks the new search corrected 17 storage VSC X records in each mode without introducing a new X error. The changes came from stressed inputs. The nominal error count stayed at three.

[Device-level dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) · [Run 14 control](run14.md) · [Opposite-label diagnostic](ambiguity.md)

## Nominal grouped development results

Each validation trajectory was excluded from its fit. Per-seed X counts and locations were identical in single-step and state-feedback replay. TNPC and NPC used seeds 97 and 211. ANPC and storage VSC used 97. Each row below counts a trajectory once. For all models only discrete path states are fed back. Electrical histories remain recorded inputs.

| Case | Labels | Control | New | False ON | False OFF | Prior clean group-channel pairs kept |
|---|---:|---:|---:|---:|---:|---:|
| TNPC | 480,000 | 2 | 2 | 2 | 0 | 6 / 6 |
| NPC | 239,988 | 1 | 1 | 1 | 0 | 11 / 11 |
| ANPC | 48,000 | 0 | 0 | 0 | 0 | 12 / 12 |
| Storage VSC | 989,910 | 0 | 0 | 0 | 0 | 30 / 30 |

| Case | Validation group | X errors in device order | Fixed | Newly wrong |
|---|---|---|---:|---:|
| TNPC | 0 | 0, 0, 0, 0 | 0 | 0 |
| TNPC | 2 | 0, 0, 1, 1 | 0 | 0 |
| NPC | 0 | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| NPC | 2 | 0, 0, 0, 0, 0, 1 | 0 | 0 |
| ANPC | 0 and 2, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 0 through 3, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 4 | 0, 0, 0, 0, 0, 0 | 0 | 0 |

The control is the previous round's joint method. All 59 previously clean group-channel pairs stayed clean. These development recordings informed earlier design decisions. Repeating seeds or perturbing a trajectory adds no independent excitation.

## Why the remaining three labels are hard

TNPC S3 and S4 and NPC S6 are ON at 80 ms and OFF at 100 ms under matching gate histories. Rebuilding the six cell trajectories from their sources reproduced the stored sample alignment. The full-precision analog inputs at the two instants differ. Whether an external device changes its state during the coming step is still unresolved.

The [offline scan](../examples/audit_admittance.py) fits a one-step law to a completed current and voltage trace.

    I[k] = a I[k-1] + b U[k] + c U[k-1]

The first and last windows give two estimates of the coefficients. The scan omits one possible transition sample and minimizes the sum of squared residuals on the two sides. A parallel conductance increase would raise b and lower c by roughly a times that increase. The program reports both estimates. It assumes one dominant change and cannot establish that an event occurred or identify its cause.

Across four development traces, five anchor fractions from 10% to 30% and two choices of calibration trace, all 40 scans located the same 100 ms transition. Windows ended before sustained gate blocking. With the opposite forward-drop group as reference and 20% anchors, the estimated increases were about 166.666 for NPC and 0.49848 for TNPC in trace units.

In a separate offline circuit check we inferred the voltage constraint space and port orientation from the other group and enumerated gate-compatible path states. Supplying an added admittance explained all three OFF labels. Supplying it one gate period earlier falsely turned off the same three devices. Applying it to all matching earlier gate histories with negative port current caused **2,273 false OFF labels** across the two positive-drop traces. This is an absolute count in a hypothetical circuit calculation. Some branch slopes lacked examples and used pooled estimates. Neither the change point nor a fitted command enters training or prediction. No independently recorded advance signal has been verified.

## Search and replay

- The [coupled graph](../portswitch_sr/modal.py) accepts `x_coupled="four"` or `"six"` to try a fixed number of synchronous voltage updates alongside the original tree. The default behavior and the one-to-three search remain available. The candidate needs zero X errors on both internal windows in both modes. If none qualifies, the original tree is returned and its external score still counts. Only the last update applies the optional half release threshold. All five storage VSC folds selected four updates under the main plan, compared with two in the control.
- The experimental [weak-current correction](../portswitch_sr/underflow.py) defaults to `x_underflow="off"`. With `"leakage"`, estimate positive conductance as the median of current divided by voltage on fitting rows with voltage above twice the forward drop and current magnitude below the configured tolerance. Require support and relative agreement within 0.0001 on fitting and checking rows. Abstain if the calibration history contains a zero in this domain. At inference, replace only an exact zero in that voltage region whose estimated current is at most 2⁻²⁵, the binary16 round-to-nearest threshold. The `"midpoint"` alternative substitutes 2⁻²⁶. The operator cannot identify the source storage format or distinguish a genuine zero from underflow. Enable it only for explicit experiments.
- Neither correction improved the formal cell X counts. In the storage VSC ablation, four updates alone matched the main path predictions at nominal precision, with joint half-precision storage and at both tested noise levels. Six updates still had X errors under perturbation. The observed gains do not establish convergence. In a separate four-update trace of 11 corrections under noise and parameter changes, four showed three-state cycles and ten still chose the wrong conduction path.

## Precision and noise

The dashboard covers 15 folds and 26 conditions per fold. All 390 input hashes and 1,560 control prediction hashes matched the preceding experiment. Single-step and state-feedback X counts below agree. Each comparison holds the input fixed. Counts refer to individual labels and include repeats of the same physical event.

| Storage VSC condition | Control X | Main X | Fixed | Newly wrong |
|---|---:|---:|---:|---:|
| Voltage only, four significant digits | 1 | 0 | 1 | 0 |
| Voltage only, three significant digits | 16 | 15 | 1 | 0 |
| Binary16, voltage and current | 19 | 17 | 2 | 0 |
| Binary16, voltage only | 3 | 0 | 3 | 0 |
| Binary16, current only | 18 | 17 | 1 | 0 |
| 100 ppm, seeds 17 / 41 / 73 | 6 / 6 / 7 | 6 / 6 / 7 | 0 | 0 |
| 500 ppm, seeds 17 / 41 / 73 | 17 / 18 / 22 | 13 / 17 / 18 | 9 | 0 |

Historical voltages and currents were perturbed with bounded uniform relative noise. Repeated lags of one sensor shared the same noise sample. Computation stayed in double precision. Storage VSC had 10 nominal path errors in single-step replay and 15 under feedback. Across the 390 paired checks, path errors fell by 11 and 17 respectively without a new path error. A separate test of ten more noise seeds did introduce one path error under 500 ppm feedback, with zero new X errors. Changing the fitted time coefficient by −0.1% or +0.1% gave 15 X errors in each direction in the four-update probe.

Joint binary16 storage left 20,048 TNPC X errors per seed, 259 and 73 for NPC and zero for ANPC. Preserving the exponent range and rounding to 14 binary fraction bits plus the leading bit reproduced all nominal primary X and path predictions on these folds. That format still preserves the three nominal mistakes.

A **post-sweep hypothesis** allowed the current law to use voltage alone or voltage shifted by one forward drop in either direction. The training and checking criteria otherwise stayed fixed. In a separate developer replay NPC joint binary16 counts fell from 259 and 73 to 18 each without new X errors. Nominal counts did not change. This exploratory result is outside the frozen search and dashboard totals. It needs another controlled sweep.

## Frozen evaluation and reproduction

The full-data refits gave 0 TNPC, 5 NPC, 0 ANPC and 0 storage VSC X errors on the same data used for fitting. TNPC still fails whole-group validation. No new candidate qualified for historical evaluation. Eligibility required a change in nominal predictions, zero grouped and full-data X errors, and clean stress checks. The [last frozen ANPC](run14.md) and [storage VSC](run13.md) evaluations remain separate.

Retained-model historical replays again had 15 TNPC, 11 NPC, 0 ANPC and 26 storage VSC X errors. The retained NPC transfer from 10 to 5 μs had 3,450 errors in 719,982 labels. The same-step storage VSC transfer had 838 in 899,910. No retained model changed. The paper's exact split, independent detailed-model excitation, closed-loop RMSE and online speed remain unverified.

Follow [data preparation](../README.md#fit-from-measured-traces) and the [coupled input specification](coupled.md). Keep holdout and transfer files separate. The optional scan accepts a headerless two-column CSV of completed port voltage and current, sampled uniformly. Both files must use the same timing, units and orientation. The reported index starts at zero.

~~~bash
python -m pip install ".[search,coupled]"
python -m portswitch_sr sweep data/npc/train.npz --plan examples/budget_npc.json --workers 6 --out runs/npc-r15 --require-zero-x
python -m portswitch_sr sweep data/vsc/train.npz --plan examples/budget_vsc.json --workers 5 --out runs/vsc-r15 --require-zero-x
python examples/audit_admittance.py port.csv --reference reference.csv
~~~

The [TNPC](../examples/budget_tnpc.json), [ANPC](../examples/budget_anpc.json), [Boolean NPC](../examples/budget_logic_npc.json) and [Boolean TNPC](../examples/budget_logic_tnpc.json) plans complete the 62 trials. Strict sweeps exit nonzero on any measured X error. Python, C99, C++11 and Fortran exports matched primary predictions on 2,477,886 nominal labels per language including repeated seeds. Additional binary16 spot checks covered 8,272 labels per language, including every changed prediction row.
