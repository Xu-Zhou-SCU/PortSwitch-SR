# Run 08 · Protecting binary switching decisions

**Three cases still have binary errors.** All published models remain unchanged. The search used development recordings only. Each new candidate failed the development criterion or was a check on an already error-free ANPC baseline. The final holdout and transfer replays used only previously frozen models.

## Paired development results

The table compares the same fold and seed against the combined method from [run 07](run07.md). It reports one seed across two whole trajectories. Seeds 97 and 211 gave identical binary counts. The one-step and state-feedback results agreed on every count shown. The two voltage-drop groups share gate timing, and the design used earlier diagnostics on these groups. This limits the evidence for generalization.

| Case | Labels | Prior X errors | Weak path and reversal | With driven-branch trend | Fixed | Newly wrong | False ON | False OFF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TNPC | 480,000 | 61 | 56 | 36 | 25 | 0 | 27 | 9 |
| NPC | 239,988 | 87 | 36 | 33 | 54 | 0 | 17 | 16 |

| Case | Validation group | Per-device X errors in channel order | Fixed | Newly wrong |
|---|---:|---|---:|---:|
| TNPC | 0 | 4, 1, 1, 0 | 25 | 0 |
| TNPC | 2 | 6, 2, 11, 11 | 0 | 0 |
| NPC | 0 | 2, 0, 0, 0, 0, 8 | 43 | 0 |
| NPC | 2 | 1, 1, 4, 0, 6, 11 | 11 | 0 |

The 12 batches included 64 PySR trials, 90 remote Boolean trials and 20 local Boolean trials. The alternative Boolean search alone ended with 1,184 TNPC errors and 38 NPC errors. ANPC maintained zero across 48,000 labels. Storage VSC retained 15 errors across 989,910 labels in five folds. No method in either stage introduced a new X error relative to its paired stage control on the measured folds. See the [progress page](https://xu-zhou-scu.github.io/PortSwitch-SR/#search) for per-method, seed, group and channel counts. Paired comparison views reuse existing trials.

The eight final TNPC and NPC fold models agreed with their exported Python, C99, C++11 and Fortran kernels on 1,439,976 labels with repeated seeds. This compares kernel outputs against the model evaluator. It does not measure accuracy against the simulator.

## Shared physical candidates

All three additions default to off. They require a positive current deadband `eps_i` and at least one declared output current. All device and port measurements are completed histories. Configurations contain no sample identifiers, timestamps or group IDs as input features.

* **Weak diode path** (`x_diode`). Require active, unchanged gates, a disabled or absent local gate, a branch current inside the deadband, and at least one loaded output outside it. The reverse voltage must exceed the forward drop plus `eps_u`. Try to separate ON from OFF using reverse branch current (`current`) or reverse voltage minus forward drop (`overdrive`). Use the midpoint between the largest OFF and smallest ON score. With only ON support use zero as the lower endpoint and only allow additions. Every observed class needs at least `x_support` fit samples. The `guarded` variant tries the current midpoint first, with the largest observed OFF score as a second fixed option. Each accepted split must agree with every eligible fit and validation label. Midpoint alone fixed one NPC error per seed. The alternate cut raised this to 41.
* **Current reversal** (`x_crossing`). During active gate holds on an undriven path, enumerate one gate condition at a time. Learn whether strong reverse branch conduction is equivalent to one orientation of an output current, requiring both classes on fit rows and exact agreement on eligible validation rows. Only vote when the last current and its linear forecast have opposite signs and both are outside the deadband. Conflicting votes retain the old decision. Reject any change that damages a correct internal X label. Historical direction equivalence can exist without a training reversal. This addition fixed ten more NPC errors per seed.
* **Driven branch** (`x_drive`). Fit an effective resistance from the median of (voltage − drop) / current on previously enabled, strongly forward conducting samples. Require `x_support` such samples. With the gate now enabled, a loaded port and a weak branch, compare this scale times the current magnitude to the forward drop plus `eps_u`. Compare the previous current (`level`) or a first-order forecast (`trend`, `supported`). The rule can only add ON. All qualifying internal labels must be ON, with a nonempty validation subset and at least two fit rows, or at least `x_support` for `supported`. The voltage scale is a search feature. It does not solve the next network state.

The trend improvement is sensitive to support. For the TNPC channels responsible for the 20 additional corrections, the comparison fired on eight fit and two validation samples per channel in the opposite trajectory. The corresponding NPC channel had three fit and one validation sample. Requiring 12 fit events removed the gain. The larger-drop TNPC fold still contains 30 errors. Ten paired commutations account for 20 of them. Checked sample histories agree with their recorded time indices. The zero-drop training trajectory lacks the corresponding OFF examples.

## Development-only selection

A full refit after cross-validation changed the underlying expressions. The retained model is the comparison for this table. Counts include the data used to choose the rules.

| Case | Retained | Refit | Fixed / newly wrong | After protection | Fixed / newly wrong |
|---|---:|---:|---|---:|---|
| TNPC | 21 | 6 | 15 / 0 | 6 | 15 / 0 |
| NPC | 33 | 22 | 13 / 2 | 20 | 13 / 0 |

The NPC refit removed 14 errors relative to the run 07 refit, but introduced two relative to the retained version. The optional protection tool selects whole rules using development labels. A replacement must correct at least one label and introduce none in either replay. The assembled model is replayed again because interacting state histories can damage a previously clean channel. A single regression rejects the entire assembly. The protection tool makes no per-row inference decisions and never writes over either input. Applying only the new operators to the original retained expressions gave no gain on the full development data.

## Reproduce

Prepare the original development traces as described in the [data guide](../README.md#fit-from-measured-traces). The example plans combine the controls and final settings from both stages. Install the optional PySR dependencies. Use new output directories.

~~~bash
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/diode_tnpc.json --workers 6 --out runs/diode-tnpc --require-zero-x
python -m portswitch_sr sweep data/npc/train.npz --plan examples/diode_npc.json --workers 6 --out runs/diode-npc --require-zero-x
~~~

For two models fitted using the same development protocol, run the separate selection step as follows.

~~~bash
python -m portswitch_sr.protect runs/base/model.json runs/refit/model.json data/npc/train.npz --out runs/protected --require-zero-x
~~~

Strict mode saves the reports and exits with status 1 on any remaining measured X error. The protection report records all input and output hashes, attempted replacements, assembly checks and final counts. Never use test data for this selection. If applied in cross-validation, both input models and the selector must use only the training complement of that fold.

## Frozen models and outstanding evidence

Original holdouts gave 15 TNPC, 11 NPC, 0 ANPC and 26 VSC errors. The retained NPC model made 3,450 errors on 719,982 labels at 5 μs after training at 10 μs. The five historical VSC transfers repeated 838 false ON decisions on 899,910 labels. The progress page lists individual results for both replays.

An offline network reconstruction conditioned on recorded states matched many ordinary VSC transitions. Four static voltage tests missed all 15 observed double-OFF events in development. The approximate network cannot supply reference switch labels. Six new gate sequences have been generated without independent simulator labels. The original TNPC holdout manifest, independent labeled scenarios, closed-loop EMT current RMSE and measured speedup remain unverified.
