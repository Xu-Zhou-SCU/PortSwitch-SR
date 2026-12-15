# Grouped parallel search

Use `sweep` to compare PortSwitch-SR settings on development trajectories. The primary requirement is **zero binary switch errors (X) on every scored label**. One error in either replay mode rules out the method on these measurements, even when the displayed percentage rounds to 100%. A missing trial leaves the comparison incomplete.

## Try a small run

From the repository root, install the package and generate two synthetic development trajectories.

```bash
python -m pip install -e .
python examples/demo.py data/sweep-demo
```

Save the following as `plan.json`. Both methods run the Boolean search without Julia.

```json
{
  "common": {"iterations": 0, "steps": 4, "width": 4, "gap": 2},
  "seeds": [97],
  "methods": {
    "base": {},
    "refined": {"residual_steps": 2, "x_min_gain": 1}
  }
}
```

```bash
python -m portswitch_sr sweep data/sweep-demo/train.npz --plan plan.json --workers 2 --out runs/demo-cv
```

The command runs four trials, one for each method and held-out trajectory. Use a fresh directory for every invocation. The demo checks installation and data flow. Its synthetic results carry no evidence about a physical converter.

## Configure a study

Prepare an NPZ as described in the [data guide](../README.md#fit-from-measured-traces). Keep independent test trajectories outside this file. Every group must be a contiguous ordered trajectory with at least two rows. Keep initial state, feature history and measurement alignment local to each trajectory.

| Plan field | Meaning |
|---|---|
| `methods` | Nonempty mapping from method IDs to keyword arguments for `search.fit`. IDs use letters, digits, underscores and hyphens and must be distinct ignoring case. |
| `seeds` | Nonempty list of unique integers from 0 through 2147483647. Every method runs every seed on every fold. |
| `common` | Optional shared fit arguments. A method replaces the entire value of an overridden key, including nested `parameters`. Omit `seed` and `verbose` from fit arguments. |
| `families` | Optional list of validation folds. Each group ID must occur exactly once across at least two nonempty folds. By default each trajectory forms its own fold. |

For example, `"families": [[0, 2], [1, 3]]` keeps related trajectories 0 and 2 together. During the first trial only 1 and 3 reach the trainer. During the second trial the roles reverse. Inner validation windows and the optional post-window history gap come from the fitting groups only. The search never opens a separate test set.

Choose integer budgets for `steps`, `iterations`, `residual_steps`, `gap` and `x_tail_steps` (all nonnegative), `width`, `blocks`, `regression_cost` and `x_min_gain` (all positive), `x_support` (at least 2) and `max_depth` (at least 8). Set `fraction` strictly between zero and one. Use JSON booleans for switches. Enabling `x_limited` requires `x_blocked` to be true in the merged method configuration.

To run PySR, install `python -m pip install -e ".[search]"` and provision Julia before scaling out. The [example search plan](../examples/parallel_search.json) uses six settings and two seeds. With two folds this makes 24 trials. Each spawned process loads the development archive independently, with Julia and BLAS threads limited to one per worker. Start with one worker and increase `--workers` according to available RAM and CPU capacity.

## Interpret the output

Open `summary.json` and inspect `methods`. The sweep counts X errors before comparing conduction-path errors (S) or expression size. It evaluates both modes on the same labels in each outer validation fold.

- **One-step replay** reads measured state history.
- **State-feedback replay** feeds predicted states forward after each group starts. Both modes use recorded voltage and current histories.

The `x_status` field records the development evidence.

| Value | Interpretation |
|---|---|
| `nonzero` | At least one measured X error. Use these results for diagnosis only. Check `complete` for missing trials. |
| `incomplete` | Some planned evidence is missing and no X error has been established. |
| `zero_on_measured_cv` | All planned seeds and folds returned complete counts with zero X errors in both modes. This applies only to these grouped validation runs. |

Within complete zero-X methods, the report compares feedback S errors, one-step S errors and mean expression nodes, in that order. Remaining complete methods are ordered for diagnosis by combined X counts, worst single-group X count and feedback X count. Incomplete methods appear last. The report preserves the same trials for both metrics. `labels` counts evaluated labels per mode across seeds, so repeated seeds increase the count without adding new scenarios.

The default exit code reports whether execution completed. For an automated zero-error check add `--require-zero-x`. It returns 1 if any method records an X error and 0 only if all methods have complete zero-X evidence on the measured validation folds. Invalid inputs and failed jobs return a nonzero error code. No command selects a deployment model. Train a final rule set on development data, freeze it and validate independent scenarios, applicable time-step transfers and closed-loop EMT behavior separately.

The output folder also contains a `manifest.json` with input and source hashes, the plan and fold assignments. Each trial has its own directory with start metadata, model, search archive, one-step predictions and per-group replay counts. On worker failures, inspect `*.error.txt` locally before retrying in a new output directory. Tracebacks can contain local paths.
