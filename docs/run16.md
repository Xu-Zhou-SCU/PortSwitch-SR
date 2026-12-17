# Run 16 · Weak currents and signed zero

**The strict X requirement is still unmet.** Three false ON labels remain at nominal precision. A controlled experiment recovered weak currents lost in half-precision storage. That improved two circuits without changing the nominal counts. No retained model changed.

[Interactive device counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) · [Run 15 control](run15.md) · [Storage audit](../examples/audit_storage.py)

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

These are the primary search results per seed. Separate Boolean reference sweeps on the cells gave two TNPC and six NPC errors. Each nominal comparison retained every previously clean group-channel pair. The primary methods preserved 59 of 59. A zero count on observed development groups leaves independent verification open.

## What changed in storage

A tiny negative IEEE floating-point value can round to −0.0. A comparison with zero then loses its direction. A sign-bit test can still recover that direction when the transport and compiler preserve signed zero. Voltage and current were rounded separately to binary16 and widened for double-precision computation. Gates, path memory and the specified forward drop stayed unchanged.

| Joint binary16 storage | Seed | Control X | New X | False ON | False OFF | Fixed | Newly wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| TNPC | 97 | 20,048 | 48 | 2 | 46 | 20,000 | 0 |
| TNPC | 211 | 20,048 | 48 | 2 | 46 | 20,000 | 0 |
| NPC | 97 | 259 | 18 | 7 | 11 | 241 | 0 |
| NPC | 211 | 73 | 18 | 7 | 11 | 55 | 0 |
| ANPC | 97 | 0 | 0 | 0 | 0 | 0 | 0 |
| Storage VSC | 97 | 17 | 17 | 0 | 17 | 0 | 0 |

The table applies to both replay modes. All 20,000 TNPC repairs per seed were on S4 in group 0. All NPC repairs were on S5 in group 0. The same devices appeared in both seeds. Counting the trials twice would overstate the number of physical events. With only current history rounded, TNPC decreased from 20,044 to 44 and NPC again reached 18 for each seed.

The 15 primary folds each used 26 input conditions. All 390 inputs and 1,560 reference prediction hashes matched the previous round. No new X or path errors appeared in the paired comparisons. Changes occurred only under joint or current-only binary16 storage. Decimal rounding and the 100 and 500 ppm perturbation tests showed no improvement. Repeated checks on these same traces informed development.

The dashboard adds four supplementary conditions. Replacing negative zeros by positive zeros in the stored voltage, current or both restored all 20,000 TNPC misses per seed. The NPC count stayed at 18. Keeping the exponent range and rounding to 14 binary fraction bits plus the leading bit reproduced every nominal path prediction in both modes. This still includes the three nominal errors.

## Optional search settings

[The implementation](../portswitch_sr/underflow.py) rewrites measured current leaves in both independent trees and shared graphs. Each lag uses its own aligned voltage. No topology, channel number, time, label or group ID chooses a rule. The default is `x_underflow="off"`. The four plans per batch form a two-by-two comparison.

| Method | Setting | Fitted voltage shift | Negative sign checks |
|---|---|---|---|
| control | leakage | 0 | Disabled |
| affine | affine | 0, +1 or −1 forward drop | Disabled |
| polarity | polarity | 0 | Enabled |
| joint | paired | 0, +1 or −1 forward drop | Enabled |

**Voltage shift.** Fit a positive conductance G by taking the median of i/(u + s Vf) on the fitting window. Try s in the order 0, +1, −1 and accept the first law meeting all checks. The measured blocking window always requires u greater than twice the forward drop and current magnitude below the configured tolerance. Each fit needs sufficient support, a checking sample, no observed true zero in the window and relative agreement within 0.0001 on both sets. Only an exact zero with estimated current no greater than 2⁻²⁵ can receive the estimate. This change alone reproduced the NPC gains.

**Polarity.** If the measured current is negative zero, the voltage sign is also negative and the forward drop is zero, substitute −2⁻²⁶, the midpoint of the small negative interval that rounds to zero. A matching signed zero in the original calibration data disables this proposal on that input. A negative current sign also vetoes positive leakage substitution. This change alone reproduced the TNPC gains. Applying a negative midpoint indiscriminately in the pilot created 19,960 new TNPC errors on the other fold. No nonzero current is replaced.

These options are experimental. The source of an exact zero cannot be inferred from the magnitude. Disable recovery for unverified encodings, genuine signed zeros or arithmetic that strips the sign. The exported Python, C99, C++11 and Fortran kernels share the sign-bit operator. Avoid fast-math transformations that discard signed zero.

## Remaining nominal failures

At 100 ms, TNPC S3 and S4 and NPC S6 still predict ON under unchanged gates. Six reconstructed cell trajectories matched the source alignment. A previous gate period has the opposite required labels. The complete measured feature vectors differ at 80 and 100 ms. The records provide no verified command announcing an external admittance change before the current electrical solve.

In a separate one-step circuit calculation, we held each observed history and gate vector fixed and varied only an assumed external admittance increment. Of 59,996 attempted pairs, 59,995 had unique solutions under both actions. One unresolved pair was excluded and remains unverified. The path vector changed in 7,061 pairs. Even after requiring agreement with the observed no-action state and robustness to two load models and parameter changes, 6,351 pairs remained ambiguous. These are hypothetical interventions under a fitted circuit approximation. They do not establish a lower bound on real-world accuracy. Testing the hypothesis requires independently varying the event timing and recording the effective command and branch parameters before the solve.

## Reproduction and limits

Follow [data preparation](../README.md#fit-from-measured-traces). Each sweep requires its own new directory. The strict option exits nonzero on a measured X failure. The storage audit should use the group listed for that fold in the sweep manifest. In the TNPC example the first fold excluded group 0. Each report is written before the optional candidate X check.

~~~bash
python -m pip install ".[search,coupled]"
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/storage_tnpc.json --workers 6 --out runs/tnpc-r16 --require-zero-x
python examples/audit_storage.py runs/tnpc-r16/control-97-0/model.json runs/tnpc-r16/joint-97-0/model.json data/tnpc/train.npz --group 0 --out intact.json --require-zero-x
python examples/audit_storage.py runs/tnpc-r16/control-97-0/model.json runs/tnpc-r16/joint-97-0/model.json data/tnpc/train.npz --group 0 --clear-sign both --out cleared.json --require-zero-x
~~~

The [NPC](../examples/storage_npc.json), [ANPC](../examples/storage_anpc.json), [storage VSC](../examples/storage_vsc.json), [Boolean NPC](../examples/storage_logic_npc.json) and [Boolean TNPC](../examples/storage_logic_tnpc.json) plans complete 76 trials. Each export language matched the primary kernels on 2,477,886 nominal labels including repeated seeds and 167,728 binary16 spot-check labels including all changed rows. The final Fortran writer imports the sign predicate only for graphs using it. Regenerating all 76 sets of kernels confirmed that this compatibility fix changes only the unused import. All six retained snapshots reproduce unchanged.

The full-development refits had 0 TNPC, 5 NPC, 0 ANPC and 0 storage VSC X errors on the fitting data. ANPC and storage VSC nominal path arrays matched the previous full refits. No new candidate qualified for historical scoring. Eligibility required changed nominal outputs, zero grouped and refit X errors and clean stress checks. Retained-model holdout replays remained at 15, 11, 0 and 26 X errors respectively. NPC transfer from 10 to 5 μs still had 3,450 errors and same-step storage VSC transfer had 838. No independent excitation, verified paper split, closed-loop RMSE or online speed result is available for these candidates.
