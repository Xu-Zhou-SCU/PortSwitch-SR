# Run 11 · Blocking voltage and return paths

**Three converters still fail the zero-X criterion.** Across matched development folds NPC improved from 22 to 8 binary errors per seed with no newly wrong labels. Nine of the 14 corrections rely on physical extrapolation into regimes missing from the corresponding training fold. The retained models are unchanged.

## Paired results

Both stages used [run 10](run10.md) as the control. The table reports stage B per seed. The grouped folds hold out entire trajectories. A second seed reuses the same labels. The two methods of replay agreed on all binary counts. Electrical histories were recorded even in state feedback. These development groups have informed method design over multiple rounds.

| Case | Labels | Control | Rebalanced | With open-path test | False ON | False OFF | Fixed | Newly wrong | Prior clean group-channel pairs kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TNPC | 480,000 | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 6 / 6 |
| NPC | 239,988 | 22 | 12 | 8 | 8 | 0 | 14 | 0 | 6 / 6 |
| ANPC | 48,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 / 12 |
| Storage VSC | 989,910 | 15 | — | 15 | 15 | 0 | 0 | 0 | 29 / 29 |

A dash means unmeasured. The multiport VSC has no unique scalar output current, so the single-port tests abstain. Stage B PySR runs used seeds 97 and 211. S errors were 2,005 and 1,008 for TNPC and 100 and 104 for NPC. The Boolean runs used seed 97. ANPC had 33 S errors. VSC had 480 one-step and 483 feedback S errors. No improvement in S offsets an X error.

| Case | Validation group | X errors in device order | Fixed | Newly wrong |
|---|---|---|---:|---:|
| TNPC | 0 | 0, 0, 0, 0 | 0 | 0 |
| TNPC | 2 | 0, 0, 1, 1 | 0 | 0 |
| NPC | 0 | 0, 0, 0, 0, 0, 0 | 2 | 0 |
| NPC | 2 | 1, 0, 1, 0, 0, 6 | 12 | 0 |
| ANPC | 0 and 2, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 0 through 3, each | 0, 0, 0, 0, 0, 0 | 0 | 0 |
| Storage VSC | 4 | 0, 0, 0, 0, 0, 15 | 0 | 0 |

NPC has six errors on gate changes and two on unchanged gates. Five of the eight errors are repeated first steps of a commutation. The subsequent step now has the correct X. Both TNPC errors occur together when port current collapses without a recorded change in gates. The recordings lack a separate command that signals that disturbance before the electrical solve.

## What changed

All new settings default to off. The [response tests](../portswitch_sr/response.py) take current commands, completed histories and a static forward drop. Only training uses a later row as an auxiliary response. Such pairs must stay inside the same group and the same fit or check window. Conflicting proposals leave X unchanged. A candidate that introduces an internal error on a correct label is rejected.

1. **Blocking voltage.** At a gate edge with nonzero load, fit the next device voltage using OFF samples on an undriven path. The predictors are the last port current, both DC rail voltages and the port current increment. Require full rank, class support and a perfect internal separator at the negative forward drop. The guarded version abstains within twice the voltage fit RMSE of this boundary. The margin is a heuristic. The point estimate introduced one new false ON in the first NPC Boolean sweep. With the margin, the edge test recovered four NPC labels per seed.
2. **Return path.** Search for a voltage loop linking a pair of ungated paths to enabled devices. Infer the orientation of each path using both signs of loaded current and require a unique match. Under held commands, test current direction, the one-step trend and the paired reverse voltages. Five NPC repairs occur at weak current. The correcting fold had 1,145 fit and 225 check rows in the wider domain, none in the weak subset. The supported mode withholds this extrapolation.
3. **Weak reverse current.** For a decaying undriven branch and growing port current, fit a conservative continuation factor from successive port increments. Predict blocking only when extrapolated current and voltage agree. This fixed one NPC label. Only one internal validation row supported that veto.
4. **OFF conductance.** Estimate the median current-to-voltage ratio with a previous disabled gate and positive voltage. During full gate blocking compare a limited current forecast against the negative drop times this conductance. One-class support requires explicit physical mode. In stage A, when electrical histories were rounded to six significant digits, TNPC improved from 6 to 2 errors. At four digits it went from 44 to 4. The correction came from a channel with no OFF counterexamples in the training window. Full precision still leaves two errors.
5. **Depth budget.** Stage A produced 12 NPC errors for seed 97 and 18 for seed 211. Both started from 22. A depth-30 expression left no room for the new S5 decision. Stage B groups shallower arguments together within associative AND and OR chains when the depth limit would otherwise be exceeded. It preserves arithmetic and the original depth limit. The depth-32 proposal now fits at depth 24. Rebalancing brought both seeds to 12.
6. **Open-path voltage.** The [trial voltage estimator](../portswitch_sr/open_path.py) searches for compatible current and voltage balances, fits OFF conductances and a loaded voltage relation, and checks the sign of its prediction against measured current. A weak driven branch can be blocked if its trial voltage lies strictly inside the drop interval. The estimator works with a positive denominator and uses multiplication at inference. This removed four more NPC errors. The relevant fit used zero drop and had no OFF examples in the tested region. Independent positive-drop trajectories are needed to assess that extrapolation.

There were 94 grouped training trials in stage A and 64 in stage B. The NPC Boolean comparison went from 27 to 13 in stage B. The [dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) includes both stages, individual seeds and all measured groups. The main cards show stage B.

## Limits and separate diagnostics

- In stage B, NPC had 8 errors under binary64 input, binary32 storage followed by binary64 arithmetic, and six significant decimal digits. Four significant digits changed three decisions relative to full precision, fixing one error and adding two on S3 for a total of 9. These are input storage tests. Fully single-precision arithmetic was not tested.
- All eight primary stage B PySR fold models matched their exported Python, C99, C++11 and Fortran kernels across 1,439,976 labels, including repeated seeds.
- A full development refit scored on the same samples gave TNPC 0 and NPC 10 errors. The original retained models still have 15/240,000 TNPC, 11/119,994 NPC, 0/24,000 ANPC and 26/395,964 VSC errors on earlier holdouts. NPC transfer from 10 to 5 μs gave 3,450/719,982 errors and historical VSC transfer gave 838/899,910. The new candidates did not use those holdouts or transfer sets.
- In a separate VSC study, using continuity of the fitted branch currents at the switching boundary to break training ties yielded 0 X errors and 10 one-step or 15 feedback S errors on the same development folds. This requires coupled voltage calculations outside the shared symbolic trainer. A −0.1% or +0.1% perturbation of the fitted inductance caused 15 or 18 X errors. The 15 recovered events repeat periodically on one channel in a single group. This result does not change the VSC count above.
- The original manuscript split remains unverified. Independently excited trajectories with reference labels, closed-loop current RMSE and runtime measurements remain outstanding.

## Reproduction

Use the [data instructions](../README.md#fit-from-measured-traces) and keep the test traces separate. The study data are excluded. Use a new output directory per run. Strict mode saves the counts and exits with status 1 if any method has measured X errors.

~~~bash
python -m portswitch_sr sweep data/npc/train.npz --plan examples/response_npc.json --workers 6 --out runs/npc-a --require-zero-x
python -m portswitch_sr sweep data/npc/train.npz --plan examples/open_path_npc.json --workers 6 --out runs/npc-b --require-zero-x
~~~

The same two plan families cover [TNPC](../examples/open_path_tnpc.json), [ANPC](../examples/open_path_anpc.json), [VSC](../examples/open_path_vsc.json) and the [NPC](../examples/open_path_npc_boolean.json) and [TNPC](../examples/open_path_tnpc_boolean.json) Boolean sweeps.
