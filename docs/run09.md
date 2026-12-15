# Run 09 · Identifying false conduction at switching events

**Three cases still fail the zero-X criterion.** The combined candidate reduced errors in both TNPC and NPC on development folds without introducing any new X errors there. No new model entered holdout evaluation. The [progress page](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) links each comparison to the underlying counts by seed, operating condition, device and replay mode.

## Paired development results

Each row covers one seed and all whole-trajectory folds. The control is the [run 08](run08.md) combination with current extrapolation. All 19 paired control expression trees matched their earlier versions. The X counts below agreed across one-step and state-feedback replay and, where repeated, across seeds 97 and 211. Repeated seeds use the same data. The two cell development groups share gate timing, and earlier observations on these groups informed the design.

| Case | Folds | Labels | Control | Combined | False ON | False OFF | Fixed | Newly wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TNPC | 2 | 480,000 | 36 | 10 | 5 | 5 | 26 | 0 |
| NPC | 2 | 239,988 | 33 | 27 | 17 | 10 | 6 | 0 |
| ANPC | 2 | 48,000 | 0 | 0 | 0 | 0 | 0 | 0 |
| Storage VSC | 5 | 989,910 | 15 | 15 | 15 | 0 | 0 | 0 |

| Case | Validation group | X errors in device order | Fixed | Newly wrong |
|---|---|---|---:|---:|
| TNPC | 0 | 3, 0, 1, 0 | 2 | 0 |
| TNPC | 2 | 3, 1, 1, 1 | 24 | 0 |
| NPC | 0 | 2, 0, 0, 0, 0, 4 | 4 | 0 |
| NPC | 2 | 1, 1, 4, 0, 6, 9 | 2 | 0 |
| ANPC | 0 and 2, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 0 through 3, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 4 | 0, 0, 0, 0, 0, 15 | 0 | 0 |

The six batches comprised 16 PySR trials for TNPC and NPC, plus 60 Boolean trials including ANPC and VSC. The Boolean controls for TNPC and NPC had 1,184 and 38 errors. The combination reduced those to 1,158 and 32. The midpoint variant introduced one false ON in each of these two Boolean batches. It was rejected. Across the primary TNPC and NPC runs, six and fourteen remaining errors occurred while all gates held their values. Four and thirteen occurred when multiple gates changed.

## Physical candidates

Both additions are disabled by default. Each requires a positive current deadband and one identifiable output current. The search uses no sample number, timestamp, trajectory ID or device-specific exception as a decision feature. The implementation uses the same procedure on each eligible port. These are hypotheses about the switching physics. They require further validation under new excitation and different numerical settings.

### Paired device voltage

[series.py](../portswitch_sr/series.py) searches for unique opposite-current partners. Require measurable simultaneous branch currents and an absolute current sum within the configured deadband throughout both internal windows. At simultaneous rising gates, identify a zero-current reference from zero forward-drop examples. Let `i` be the last output current, `v` the difference of the two completed device voltages and `z = v/i`.

1. Fit `i_post ≈ i f(z)` on contracting events with `abs(i_post) < 0.5 abs(i)`. The next row's lagged current serves only as a training or validation target. Both rows must belong to the same trajectory and the same side of the internal split. No future reading enters the exported rule.
2. Fit a linear or quadratic polynomial in standardized z using `x_series_order` of 1 or 2. Require both current directions, one supported simple root A in range, a well-conditioned fit and lower internal validation error than predicting zero.
3. At inference require simultaneous gate rises, a loaded port and in-range current magnitude and voltage-to-current ratio. Suppress both ON predictions when `abs(v − A i) + 2 RMSE_fit / abs(f′(A)) < 2 vfvd`. The margin estimates local voltage uncertainty. It gives no coverage guarantee. The final expression uses multiplication and comparison without runtime division.

In the TNPC zero-drop reference there were 394 fit pairs and 94 internal checks. The fitted root was 2.006118645 and the voltage margin was about 2.274 × 10⁻⁶ in recording units. Only four observations lay above the root, with 390 below. The quadratic test fixed 20 false ON labels at ten paired events. The linear test fixed 18. Requiring 12 observations on each side removed this improvement. The reverse fold lacked zero-drop references, so the test abstained.

### Agreement of linear separators

[envelope.py](../portswitch_sr/envelope.py) tries `x + k Δ` in either orientation for k from −4 to 4 in quarter steps in these plans. Retain separators with both classes supported in the fitting window and no mistakes in either internal window. Use the lowest fitted ON score as the inclusive threshold. For each retained family, disagreement keeps its prior decision. The family can contain a single separator.

* During gate holds, consider a strongly reverse-conducting undriven branch under load. Use the port or branch current with the output current difference. Unanimity can add or veto ON.
* During a gate transition, consider a weak undriven branch under load with at least one enabled gate. Use the device voltage with the difference between the declared split-link voltages. Unanimity can only add ON.

Use `x_envelope` of `hold`, `edge` or `both`. The experimental `midpoint` setting changes the threshold convention. The default `x_event_support` is four. The TNPC hold rule fixed six labels and the NPC edge rule fixed six. VSC has multiple output currents, so these new single-port rules abstain.

## Refits, sensitivity and independent evidence

These refit numbers are **in-sample**. Each comparison starts at the retained run 05 model. The last column applies the new tests directly to the previous protected expressions in a separate development diagnostic.

| Case | Retained X errors | Full refit | Fixed / newly wrong | After whole-channel protection | Previous protected rules with new tests | Fixed / newly wrong |
|---|---:|---:|---|---:|---:|---|
| TNPC | 21 | 0 | 21 / 0 | 0 | 0 | 21 / 0 |
| NPC | 33 | 13 | 22 / 2 | 20 | 11 | 22 / 0 |

Both NPC regressions were on the sixth channel. Rejecting its entire refitted rule also discarded nine corrections. Starting from previously protected rules avoided these regressions on development data. Neither this result nor the TNPC zero on 480,000 fitted labels meets the grouped validation criterion.

* Rebuilding the six development cell trajectories from their original files reproduced all prepared features, time indices and targets exactly. The original manuscript split remains unverified. Fresh labeled excitations are still needed.
* Storing analog histories as binary32 and evaluating in binary64 left all X and S predictions unchanged in the control and combined runs. Rounding histories to six significant digits instead increased TNPC errors from 10 to 14, with four new missed diode conduction labels. Four significant digits produced 50 errors. This test varied storage precision only.
* Across eight combined PySR fold models the exported Python, C99, C++11 and Fortran kernels matched the evaluator on 1,439,976 labels including repeated seeds. This verifies export equivalence.
* A separate three-phase circuit reconstruction recovered all 15 VSC turn-offs on the development folds. Two rounds of half-step trial solves used topology assumptions and model identification. Changing the inductance by −0.1% or +0.1% produced 15 or 18 X errors respectively. This diagnostic remains outside the symbolic trainer. Its design saw the development groups.
* Replaying only the retained models on the original holdouts gave TNPC 15/240,000, NPC 11/119,994, ANPC 0/24,000 and VSC 26/395,964 X errors. NPC transfer from 10 to 5 μs gave 3,450/719,982. Historical VSC transfer gave 838/899,910. Both replay modes use recorded analog measurements. Independent generalization, closed-loop EMT current RMSE and speed remain unverified.

## Reproduce the search

Prepare the original development recordings using the [data guide](../README.md#fit-from-measured-traces). Install the optional search dependencies for PySR. Keep test files separate. Use fresh output directories. The repository distributes plans and summaries only for these experiments.

~~~bash
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/series_tnpc.json --workers 3 --out runs/series-tnpc --require-zero-x
python -m portswitch_sr sweep data/npc/train.npz --plan examples/series_npc.json --workers 3 --out runs/series-npc --require-zero-x
~~~

The remaining configurations are [TNPC Boolean](../examples/series_tnpc_boolean.json), [NPC Boolean](../examples/series_npc_boolean.json), [ANPC](../examples/series_anpc.json) and [storage VSC](../examples/series_vsc.json). Strict mode saves reports then exits with status 1 if any measured X error remains. Review results by seed, group, channel and replay mode before attempting a full refit. Use only development data for selection. Never infer a pass from missing tests or rounded percentages.
