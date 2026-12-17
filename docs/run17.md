# Run 17 · Windows preview and measured X limits

[Windows x64 application](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev14) · [Desktop guide](../desktop/README.md) · [Device counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) · [Run 16 control](run16.md)

All four candidates are within the single-digit X limit on the recorded nominal-step holdouts. **Both transfer evaluations exceed the limit.** Historical recordings have been examined before. New excitations, the exact manuscript split, closed-loop current RMSE and execution speed remain unverified.

## What ships

The Windows x64 application runs offline. It can fit Boolean rules, load a supplied model, compare single-step and state feedback on labeled recordings, and export Python, C99, C++11 and Fortran. It bundles the four full-development refits from the first common seed, 97, in [a separate versioned directory](../desktop/models17). Previously published snapshots are unchanged. The full symbolic and coupled fitting procedures remain available in Python.

The criterion changed after freezing grouped training and before scoring the new full refits on historical holdouts. Count false ON plus false OFF across **all devices and trajectories** in each complete evaluation set. Score every model, seed and replay mode separately. Zero stays distinct, 1–9 errors are within tolerance, and 10 or more exceed it. Missing evidence cannot qualify. No path score cancels an X error. We retained the stricter zero-error checks and all raw counts. The new threshold allowed historical measurement without requiring changed nominal predictions or zero errors on every perturbation.

| Historical holdout | Step | Labels | Prior X | False ON | False OFF | Fixed | Newly wrong | X | S one-step / feedback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TNPC | 5 μs | 240,000 | 15 | 1 | 2 | 15 | 3 | 3 | 3 / 3 |
| NPC | 10 μs | 119,994 | 11 | 2 | 1 | 8 | 0 | 3 | 9 / 9 |
| ANPC | 50 μs | 24,000 | 0 | 0 | 0 | 0 | 0 | 0 | 9 / 9 |
| Storage VSC | 50 μs | 395,964 | 26 | 5 | 0 | 21 | 0 | 5 | 8 / 10 |

Counts above apply independently to both X modes. Both cell seeds 97 and 211 produced identical historical predictions for TNPC and NPC respectively. No seed was selected using these scores. The executable reproduced all eight historical path matrices from the frozen native-kernel audit on 779,958 labels per mode. A negative test confirmed rejection of the mismatched NPC step with timestamps present.

| Transfer | Seed | Prior X | False ON | False OFF | Fixed | Newly wrong | X | Clean group-channel pairs retained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NPC 10 to 5 μs | 97 | 3,450 | 2,266 | 3,041 | 238 | 2,095 | 5,307 | 4 / 6 |
| NPC 10 to 5 μs | 211 | 3,450 | 2,362 | 3,041 | 238 | 2,191 | 5,403 | 4 / 6 |
| Storage VSC, new gates at 50 μs | 97 | 838 | 838 | 0 | 0 | 0 | 838 | 6 / 6 |

NPC transfer has 719,982 labels and storage VSC transfer 899,910. Both modes gave the same X counts. Avoid deploying the nominal-step rules across other steps or controllers without revalidation.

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

Full-development replay on fitting trajectories gave X counts of 0, 5, 0, 0 in table order. The nominal false ON labels in grouped validation remain on TNPC S3, S4 and NPC S6. A synthetic intervention study supports checking external network commands when available. Inserting spurious commands introduced errors on recordings, even with uncertainty checks. Actual pre-solve commands remain unavailable.

## Series current recovery

Start from the [paired voltage shift and sign policy](run16.md). Search for a unique oppositely oriented series current on the fit window. Check both lags on fitting and internal validation samples. At each lag the maximum absolute current sum must be within 128 double-precision epsilons times the maximum current magnitude. Require excitation and reject ambiguous matches. Withhold recovery if the proposed trigger already fires on calibration data.

For positive forward drop, require negative zero on the reverse branch and positive zero on its partner. The measured reverse voltage must reach the negative drop. The partner voltage must exceed the positive drop. Restore a small negative current of −2⁻²⁶. The main method also requires both the latest partner voltage and its one-step linear extrapolation to stay above the drop. The graph uses only completed histories. Devices without a calibrated pair retain the earlier policy. All options are off by default.

| TNPC joint binary16, per seed and mode | Option | Errors | Fixed | Newly wrong |
|---|---|---:|---:|---:|
| Control | paired | 48 | 0 | 0 |
| Static | series | 9 | 40 | 1 |
| Twice the drop | series_wide | 30 | 18 | 0 |
| Joint | series_trend | 8 | 40 | 0 |

The joint method kept two false ON and six false OFF labels per seed. Rounding only currents changed 44 errors to 4. Removing current sign bits brought the joint binary16 count back to 20,048. On joint binary16 NPC remained at 18, ANPC at zero and storage VSC at 17. All 390 paired inputs matched run 16. Across 26 conditions and six model-seed combinations, 41 had zero errors, 81 were within tolerance with nonzero errors and 34 were over the limit in each mode. The main combination fixed 160 repeated records per mode with no new X errors. Nominal counts stayed unchanged.

## Separate numerical cycle experiment

[Cycle replay](../portswitch_sr/cycles.py) requires a selected four-trial two-mode network, half persistence and an independently matched line sensor for each voltage block. Both sensor lags must agree with training currents. For a repeated nonstationary path, enumerate only changing ports, up to 4,096 combinations per row, checking the complete state map. Without a root, use an eligible persistent path or require unanimous conduction across 12 weighted current and voltage projections. These proposals change OFF to ON only. This numerical extension is separate from the deployed scalar graphs.

Across 26 repeated input conditions for storage VSC, single-step X errors fell from 206 to 88 and feedback from 236 to 88. Both kept 749 of 749 previously clean condition-group-channel combinations, with 47 false ON and 41 false OFF records remaining. Ten further noise seeds at 100 and 500 ppm gave 216 to 147 in both modes, preserving 550 of 550. Neither check added X or path errors. Totals pool repeated measurements. Nominal X stayed at zero.

## Reproduce with development data

Prepare whole trajectories following [the input guide](../README.md#fit-from-measured-traces). Use a new directory per sweep. The study packs are excluded from the distribution. The standard zero-error option is still supported. The limit checker exits 0 within tolerance, 1 over it and 2 for incomplete or inconsistent evidence.

~~~bash
python -m pip install ".[search,coupled]"
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/series_current_tnpc.json --workers 6 --out runs/tnpc17
python examples/check_limits.py sweep runs/tnpc17 data/tnpc/train.npz --method joint --limit 9 --out counts.json
python -m portswitch_sr sweep data/vsc/train.npz --plan examples/series_current_vsc.json --workers 4 --out runs/vsc17
python examples/audit_cycles.py data/vsc/train.npz runs/vsc17/joint-97-4 --storage sig3 --out cycles.json
~~~

The [TNPC](../examples/series_current_tnpc.json), [NPC](../examples/series_current_npc.json), [ANPC](../examples/series_current_anpc.json), [VSC](../examples/series_current_vsc.json), [Boolean TNPC](../examples/series_current_logic_tnpc.json) and [Boolean NPC](../examples/series_current_logic_npc.json) plans comprise 76 trials. Per export language, 2,477,886 nominal labels and 6,272 binary16 spot checks including changed rows matched.
