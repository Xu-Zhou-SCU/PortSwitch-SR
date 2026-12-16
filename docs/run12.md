# Run 12 · Predicting small currents during commutation

**The symbolic search still fails the zero-X requirement on three converters.** In both NPC seeds the new tests removed one false ON from S1 and one from S3. Six remain on S6. The optional coupled-port study reached zero X errors on the measured storage VSC groups but failed a parameter perturbation check. All four retained models are unchanged.

## Whole-trajectory development folds

The control reproduced all 19 [run 11](run11.md) stage B main rule sets exactly. The table reports one seed at a time. For TNPC and NPC, seeds 97 and 211 gave identical X predictions. ANPC and VSC used seed 97. Single-step and state-feedback X predictions matched at every position. State feedback still used recorded electrical histories. Prior rounds used these groups to design the method.

| Case | Labels | Control | Increment alone | Combined | False ON | False OFF | Fixed | Newly wrong | Prior clean group-channel pairs kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TNPC | 480,000 | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 6 / 6 |
| NPC | 239,988 | 8 | 7 | 6 | 6 | 0 | 2 | 0 | 9 / 9 |
| ANPC | 48,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 / 12 |
| Storage VSC | 989,910 | 15 | — | 15 | 15 | 0 | 0 | 0 | 29 / 29 |

The dash marks an unmeasured variant. The single-current tests abstain on the multiport VSC. The combined rules preserved every previously correct X label. Of 62 group-channel pairs, 56 started clean and 58 ended clean. S errors for the two seeds were 2,005 and 1,008 on TNPC and 98 and 102 on NPC. ANPC had 33. VSC had 480 single-step and 483 feedback S errors. A better S count cannot offset an X error.

| Case | Validation group | X errors in device order | Fixed | Newly wrong |
|---|---|---|---:|---:|
| TNPC | 0 | 0, 0, 0, 0 | 0 | 0 |
| TNPC | 2 | 0, 0, 1, 1 | 0 | 0 |
| NPC | 0 | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| NPC | 2 | 0, 0, 0, 0, 0, 6 | 2 | 0 |
| ANPC | 0 and 2, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 0 through 3, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 4 | 0, 0, 0, 0, 0, 15 | 0 | 0 |

There were 64 grouped trials in six batches. The additional Boolean NPC control had 13 errors. Each new test alone left 12 and both together left 11 under either tested voltage margin. The [dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) shows the batches, seeds and per-device counts.

## Two optional symbolic tests

Both tests reuse automatically matched current and voltage balances. During calibration each consecutive pair must lie within a single fit or check window and group. Only commands, completed histories, known parameters and fitted coefficients enter the exported expressions. Both tests can only veto conduction. Conflicting proposals defer to the previous rule.

1. **Held commands.** Enable `x_open_path` and set `x_open_mode` to `delta`. The [increment estimator](../portswitch_sr/open_path.py) subtracts the previous local balance before computing the trial OFF voltage. It regresses the next change in port current magnitude on the last change and a lagged return-path voltage. Only pairs ending in positive branch current enter that regression. It must improve on the original continuation rate on both fit and check pairs. The predicted sign must agree on all usable pairs and X on all covered internal rows. Otherwise the original trial is retained. In the correcting fold, 35 fit and 12 check pairs supported the update. The check RMSE of the current increment fell from 3.26 × 10⁻⁶ to 1.75 × 10⁻⁶. This removed one S3 error. The zero-drop fit still contained no direct OFF examples in that domain.
2. **Gate changes.** Set `x_path_response` to `maximum`. The [blocking estimator](../portswitch_sr/path_response.py) requires a unique matched path to the undriven device and an incoming rising gate. It fits the target OFF voltage on reverse-conduction pairs using the port current, its increment and two rail voltages. All four inputs must lie strictly inside their respective fit ranges. The estimated voltage plus the forward drop must exceed the largest absolute fit residual. The alternative `guarded` margin uses twice the fit RMSE. Both are empirical safeguards. Every veto is checked against all internal gate events including the other direction. The correcting fold supplied 125 fit and 29 check pairs with a maximum fit residual of 2.21 × 10⁻⁴. This removed one S1 error.

Both corrections transfer from a zero-drop training trajectory to a positive-drop development trajectory. Neither establishes generalization to independent excitations.

## What still fails

- Five NPC errors are repeated first steps of commutation. Twelve separate current or voltage regressions missed the collapse even when they matched internal switching labels. The sixth NPC error coincided with both TNPC errors at 0.1 s under held gates. Reconstructing the six cell development traces from source records reproduced every input and label. We found no recorded command preceding the abrupt current change. Time, row indices and post-solve currents cannot trigger a correction.
- With electrical histories stored as binary32 or six significant decimal digits and evaluated in binary64, primary X counts were unchanged. Four digits reintroduced one NPC S1 error and two TNPC errors. The four-digit NPC total was 7, TNPC 4. The eight primary PySR models agreed with exported Python, C99, C++11 and Fortran kernels across 1,439,976 labels including repeated seeds.
- The [optional coupled-port API](coupled.md) estimated two current modes and used two scalar voltage trials. Its five VSC development folds had 0/989,910 X errors in both replay modes. All 15 corrections came from one group and device. Reordering ports and refitting preserved predictions. The streaming implementation matched feedback state by state. Reducing the fitted time coefficient by 0.1% produced 18 X errors. Increasing it by 0.1% produced 15. The main symbolic model still has 15 false ON labels.
- Scoring full development refits on their own inputs yielded TNPC 0 and NPC 10 errors per seed. Retained-model holdout replays still had TNPC 15/240,000, NPC 11/119,994, ANPC 0/24,000 and VSC 26/395,964 X errors. Retained NPC transfer from 10 to 5 μs had 3,450/719,982 and VSC historical transfer 838/899,910. New candidates did not access these evaluations. The original paper split, fresh independent labels, closed-loop current RMSE and simulator speed remain unverified.

## Reproduction

Follow the [trace preparation instructions](../README.md#fit-from-measured-traces). Keep test and transfer archives separate. The study recordings are excluded. Strict mode saves results in a new directory and returns a nonzero status for any measured X error.

~~~bash
python -m pip install ".[search,coupled]"
python -m portswitch_sr sweep data/npc/train.npz --plan examples/increment_npc.json --workers 6 --out runs/increment-npc --require-zero-x
python examples/evaluate_coupled.py data/vsc/train.npz --out runs/coupled-development
~~~

The other five plans cover [TNPC](../examples/increment_tnpc.json), [ANPC](../examples/increment_anpc.json), [VSC](../examples/increment_vsc.json), [Boolean NPC](../examples/increment_npc_boolean.json) and [Boolean TNPC](../examples/increment_tnpc_boolean.json).
