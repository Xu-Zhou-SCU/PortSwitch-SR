# Run 07 · Gate holds and split-link voltage

The binary zero-error criterion remains unmet. No published model has changed. This run compared methods on development trajectories, then replayed the **unchanged** published models on previously recorded checks. The new candidate rules were excluded from final holdout evaluation because their grouped development tests still failed.

## Development results

Each method held out one complete voltage-drop trajectory at a time. The table gives counts for **one seed** across both folds. Seeds 97 and 211 gave the same X counts. The one-step and state-feedback counts also agreed. Both replays use recorded voltages and currents.

| Case | Labels | Paired control X errors | Corrected | Newly wrong | Remaining | False ON / false OFF |
|---|---:|---:|---:|---:|---:|---:|
| TNPC | 480,000 | 1,316 | 1,255 | 0 | 61 | 27 / 34 |
| NPC | 239,988 | 182 | 95 | 0 | 87 | 23 / 64 |

The controls use the same fold, seed and underlying search settings with the new refinements disabled. The held-out groups gave 31 and 30 TNPC errors and 53 and 34 NPC errors. ANPC remained at zero X errors on 48,000 development labels. The storage VSC had 15 X errors on 989,910 labels under five-fold validation with the hold refinement alone. It has no declared split-link pair.

The operator design was informed by development diagnostics. The two cell trajectories per topology share gate timing. Repeating seeds or using more processors does not increase the number of independent operating scenarios. A total of 151 sweep trials ran across 11 batches. Eight separate from-scratch fits of the combined method reproduced the model objects obtained by refining the matched control expressions. Exported Python, C99, C++11 and Fortran predictions agreed on all 1,439,976 scored labels across those eight runs.

**Full development refits** gave 6 TNPC and 36 NPC X errors for each seed. Relative to the retained models on the same development data, TNPC fixed 15 and introduced zero. NPC fixed 13 and introduced 16. The change in this comparison includes the base search settings. Applying just the two new operators to the retained expressions in an exploratory development replay reduced NPC from 33 to 24 errors with no new errors. The other three counts stayed unchanged.

## Reproduce the search

Supply development recordings with the history convention in the [data guide](../README.md#fit-from-measured-traces). The plans below require the original column names for the two split-link voltages. Install the optional PySR dependencies and use a new output directory.

~~~bash
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/hold_tnpc.json --workers 4 --out runs/hold-tnpc --require-zero-x
python -m portswitch_sr sweep data/npc/train.npz --plan examples/hold_npc.json --workers 4 --out runs/hold-npc --require-zero-x
~~~

Each plan pairs the control with the combination. Strict mode returns 1 after writing the reports if any scored X error occurs. Inspect the individual counts by seed and trajectory in the [progress page](https://xu-zhou-scu.github.io/PortSwitch-SR/#search).

### Continuation during unchanged commands

`x_hold` defaults to `off`. The context requires complete previous gates, at least one enabled gate and an unchanged command vector. The local evidence compares the previous device voltage with the signed forward drop including any voltage deadband. Only a gate-enabled device can conduct in the forward direction. Reverse evidence can activate a diode.

* `level` considers a replacement. `directional` also considers adding ON evidence or vetoing an ON prediction independently. `agreement` requires supporting extrapolated current polarity for a one-sided edit.
* `weak` restricts the domain to a locally enabled gate with the branch current and every declared output current at or below `eps_i` in absolute value. Missing port currents or a nonpositive tolerance disable this refinement.
* `weak_limited` uses the same domain. For the two completed voltage samples u1 and u2, set d = u1 − u2. Use u1 + d if |d| ≤ |u1| and u1 otherwise. This reuses the jump limiter from the blocked-gate experiment.

Candidates that harm a correct inner fit label are discarded. The chosen candidate is vetoed if it harms a correct inner validation label. An equal fit can retain forward-drop dependence that disappears when all training drops are zero. Gaps after validation windows are unscored during this selection. No guarantee extends to unobserved scenarios or feedback.

### Gate transitions with a split DC link

`x_rails` is an optional pair of previous voltage column names in the same units as the device voltage. At a single rising or falling gate edge, require an active gate and at least one output current magnitude above `eps_i`. Search

~~~text
z = previous device voltage + k × (first rail voltage − second rail voltage)
~~~

Both comparison directions and all integer k from −`x_span` through +`x_span` are considered. The default span is 4. Equivalent edge masks on the inner fit rows count once. A candidate must separate both classes on the fit rows, with at least `x_support` examples of each class. The widest separation divided by √(1 + k²) wins. The threshold is placed between the two nearest classes. All eligible inner validation labels must then agree. The final comparison is compiled into the existing symbolic grammar. The integer weight is an empirical coefficient.

With only two examples required per class, the NPC setting introduced four new X errors across the two seeds despite reducing the total. Raising support to 12 avoided these regressions on the measured outer folds. This setting is included in the two example plans.

## Transfer of the retained VSC model

Five other historical trajectories at 50 μs have different gate sequences and no exact 67-column input rows in common with the development archive. Two cumulative bus-current channels were converted to branch currents by subtracting adjacent measurements at the same timestamp. All three phase current balances and rail voltage sums were checked before prediction. The raw recordings were preserved.

| Forward drop | 0 | 1e−6 | 5e−6 | 1e−5 | 1.5e−5 |
|---|---:|---:|---:|---:|---:|
| X errors among 179,982 labels per trajectory | 0 | 96 | 137 | 220 | 385 |

All 838 X errors in 899,910 labels were false ON. Feeding back the predicted state left the X errors unchanged. S errors rose from 39,793 to 40,081. Earlier research used these files, so this transfer is historical evidence. New independent excitations, the original TNPC holdout manifest and closed-loop EMT validation remain outstanding.
