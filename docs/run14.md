# Run 14 · Path persistence and input precision

**The zero-X requirement still fails.** Three false ON labels remain in the nominal development folds. Holding a conducting path near its release voltage removed one storage VSC error when both currents and voltages were stored to four significant digits, and one at five digits. Those tests exercise the same development trajectories. Only ANPC qualified for a new frozen historical replay. No retained model changed.

[Progress and device counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) · [Opposite-label neighbors](ambiguity.md) · [Run 13 control](run13.md)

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

### Why a local correction can fail

The three remaining errors coincide with a current collapse at 100 ms under unchanged gates. The earlier 80 ms sample has the opposite correct X label on all three affected channels. In each case it is the nearest correctly classified counterexample in the same group with identical gates, gate history, state history and forward drop. The [diagnostic](ambiguity.md) measures the smallest common relative error radius at which all analog measurement intervals can overlap. TNPC S3 and S4 require about 0.03659% and NPC S6 about 0.25575%. This assumes independently varying features. The nominal inputs are distinguishable.

A separate retrospective check matched gates, prior states, time since a gate change and the two latest port current and split-link voltage observations within 0.5% of each failure. Even with the affected devices given in advance, forcing OFF would correct three labels and introduce nine false OFF labels. This edit was rejected. No time, group or event index enters the predictor. Rebuilding six cell trajectories from the sources confirmed alignment. No independently logged command announcing this disturbance before electrical solution was identified.

## Optional search setting

The [local proposal](../portswitch_sr/persistence.py) and [coupled graph](../portswitch_sr/modal.py) use the same dimensionless release factor. Set `x_persistence` to `"half"` for the primary method, `"zero"` for the wider continuation region, or `"off"` for the default. These are hypotheses about a trial voltage close to a decision boundary. They leave identified circuit conductances and the specified device drop unchanged.

- For independent trees, the two completed voltages and currents must support the same conducting direction. A present gate must be unchanged. Forward conduction requires an enabled gate. The trial voltage is twice the last voltage minus the preceding voltage, oriented in that direction. Propose ON only in the open interval between the release fraction of the drop and the full drop. Require strong-current support in the fitting window and a qualifying history in the checking window. A false ON proposal in either window or an excessive tree depth vetoes the edit. The archive reports direct hits separately from support. Stable histories can qualify without a direct hit in the interval, so extrapolation is possible.
- For the coupled graph, the host path must match the older path reconstructed from completed measurements and the gate must be unchanged. Only the boundary of that conducting direction moves toward zero on the **last** trial. All intermediate trials use their original thresholds. Graph selection retains the internal zero-X checks on both replay modes. Calibration used 26,398 prefix samples per training trajectory. All five primary folds selected two trials.

## Precision and perturbation

The method was designed after inspecting development sensitivities. These are paired development checks, with the same input given to both methods in each comparison. The dashboard exposes 26 conditions across 15 fold and seed combinations, including mixed precision and individual group-channel counts. No paired condition introduced a newly wrong X label relative to the control at the same precision. Relative to nominal double precision, several conditions still introduced errors.

| Storage VSC, 989,910 labels | Single-step control → new | Feedback control → new |
|---|---:|---:|
| Double or single precision storage | 0 → 0 | 0 → 0 |
| Four or five significant digits, both quantities | 1 → 0 | 1 → 0 |
| Four significant digits, voltage only | 2 → 1 | 2 → 1 |
| Six significant digits, voltage only | 1 → 0 | 1 → 0 |
| Three significant digits, both quantities | 45 → 45 | 60 → 60 |
| Half precision storage | 19 → 19 | 19 → 19 |
| 100 ppm, seeds 17 / 41 / 73 | 6 / 6 / 8 → 6 / 6 / 7 | 6 / 6 / 8 → 6 / 6 / 7 |
| Time coefficient h reduced by 0.1% | 18 → 17 | 18 → 17 |
| Time coefficient h increased by 0.1% | 15 → 15 | 15 → 15 |

Arithmetic remained binary64. Perturbations were bounded relative errors, with each sensor's error shared across overlapping history lags. The 500 ppm trials still had 17, 18 and 22 storage VSC errors. Half precision also left 20,048 TNPC errors per seed. The fitted parameter stress check changes only the coefficient h. It does not simulate a new time step.

## Frozen evaluation and reproduction

The ANPC seed-97 refit passed the nominal, precision and disturbance prerequisites. After locking the model and evaluation inputs, one historical holdout replay gave **0 false ON, 0 false OFF, 0 fixed, 0 newly wrong out of 24,000 labels** and 9 path-state errors in each mode. The retained ANPC model already had zero X errors. No independent ANPC excitation was available. TNPC and NPC failed grouped validation. Storage VSC failed perturbation checks. Their new candidates did not enter historical holdout or transfer scoring. The dashboard preserves the [previous frozen VSC results](run13.md).

Retained-model historical replays were unchanged. TNPC, NPC, ANPC and storage VSC had 15, 11, 0 and 26 X errors. The retained NPC transfer from 10 to 5 μs had 3,450 errors in 719,982 labels. The retained storage VSC transfer at the same 50 μs interval had 838 in 899,910. The paper's precise split, new independent excitations, closed-loop RMSE and online speed remain unverified.

Follow [data preparation](../README.md#fit-from-measured-traces) and the [coupled input specification](coupled.md). Keep historical holdout and transfer files outside the training directory.

~~~bash
python -m pip install ".[search,coupled]"
python -m portswitch_sr sweep data/npc/train.npz --plan examples/persist_npc.json --workers 6 --out runs/npc-r14 --require-zero-x
python -m portswitch_sr sweep data/vsc/train.npz --plan examples/persist_vsc.json --workers 5 --out runs/vsc-r14 --require-zero-x
~~~

The [TNPC](../examples/persist_tnpc.json), [ANPC](../examples/persist_anpc.json), [Boolean NPC](../examples/persist_logic_npc.json) and [Boolean TNPC](../examples/persist_logic_tnpc.json) plans complete the 62 trials. Strict mode exits nonzero on any measured X error including controls. Python, C99, C++11 and Fortran exports matched the primary predictions on 2,477,886 labels each, counting repeated seeds.
