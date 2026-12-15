# Run 05 · Gate-edge calibration

These two research candidates were trained with the same port grammar and PySR search settings as their respective [NPC](../NPC) and [TNPC](../TNPC) predecessors. The additional setting is `"residual_steps": 6`. Commands to train after preparing the data are

~~~bash
python -m portswitch_sr fit data/npc/train.npz --config models/run05/NPC/config.json --out runs/npc05
python -m portswitch_sr fit data/tnpc/train.npz --config models/run05/TNPC/config.json --out runs/tnpc05
~~~

## How the rule changes

The earlier NPC model made 767 path errors across its development traces. A gate changed at 756 of those positions. The search now considers each gate edge in both directions and an unconditioned alternative. For each binary task it tries adding a clause for false negatives or vetoing a clause for false positives. Real-valued signals are previous port measurements, their first differences and one-step extrapolations. The algorithm orders the active fitting rows by signal value, merges equal values and uses cumulative sums to find the interval with the greatest reduction in errors. Each correction counts +1, each newly incorrect label counts −1. The minimum net gain per step is four fitting labels. The new candidates enter the same complexity filter and validation replay as the other expressions.

No named switch, topology-specific threshold or prescribed gate pattern enters the operator library. Device identity and fitted thresholds occur in generated expressions. A gate edge uses the current and previous commands. The voltage and current measurements are all from earlier steps.

## Selection before test replay

Both candidates had to reduce S errors without increasing X errors on validation windows and on development replay with state feedback. We also required zero gate violations. The development pool includes the validation windows. Detailed counts and expression sizes are in each `development.json`.

| Model | Validation S errors | Development S errors with feedback | Expression nodes |
|---|---:|---:|---:|
| NPC | 145 → 15 | 767 → 43 | 239 → 348 |
| TNPC | 120 → 4 | 574 → 21 | 454 → 486 |

## Replay after freezing

| Model and sampling interval | Scored labels | X errors | S errors | S corrected | S newly wrong | S still wrong |
|---|---:|---:|---:|---:|---:|---:|
| [NPC 10 μs](NPC/evaluation.json) | 119,994 | 213 → 11 | 380 → 17 | 366 | 3 | 14 |
| [TNPC 5 μs](TNPC/evaluation.json) | 240,000 | 292 → 15 | 292 → 15 | 277 | 0 | 15 |
| [NPC 10 μs applied at 5 μs](NPC/transfer_5us.json) | 719,982 | 3,959 → 3,450 | 5,009 → 3,905 | 1,184 | 80 | 3,825 |

The Python, C99, C++11 and Fortran kernels agree label for label with the vectorized expressions on the two in-domain tests. The extra transfer test uses recorded traces at half the training time step. It remains substantially harder, especially for the two ungated diode groups.

Earlier development rounds had already inspected these voltage-drop settings. This replay quantifies the change against the previous snapshots. Independent load and controller scenarios are still needed. Recorded electrical histories are used even during state feedback. No closed-loop current accuracy or EMT solver speedup is inferred.
