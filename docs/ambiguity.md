# Diagnosing nearby observations with opposite switch labels

Use `ambiguity_report` to find a correctly predicted counterexample near each binary switch error. This is a retrospective audit of labeled traces. It does not modify the estimator, its thresholds, or its inputs.

## Example

```python
import numpy as np
from portswitch_sr.ambiguity import ambiguity_report
from portswitch_sr.physics import Trace

trace = Trace(
    X=np.array([[1., 3.], [1., 4.], [0., 3.]]),
    names=["G1", "current_prev"],
    y=np.array([[0], [1], [0]]),
    channels=["S1"],
    group=np.zeros(3, dtype=int),
)
pred = np.array([[1], [2], [0]])
report = ambiguity_report(trace, pred, max_rows=100, max_errors=10)
witness = report["witnesses"][0]
assert witness["neighbor_row"] == 1
assert np.isclose(witness["radius"], 1 / 7)
```

Pass exactly one of `pred` or `model`. For a fitted one-step model, use `ambiguity_report(trace, model=model)`. Model input and output names must match the trace in order. For a saved prediction or a separately computed rollout, pass its aligned rows-by-channels matrix as `pred`. The caller must ensure that the trace contains the histories used in that prediction. States use 0 for OFF, 1 for a conducting diode and 2 for a conducting IGBT. Both 1 and 2 count as ON. A binary matrix also works.

## Matching

Each incorrect row and channel defines a separate query. The reference row must belong to the same group and have the opposite true ON/OFF state on that channel. Its prediction must be correct on that channel. The other channels may have errors.

All available current gates, gate histories, state histories and `vfvd` match exactly. The search compares every remaining completed analog history column, including earlier lags. Timestamps and sample order are excluded from the distance. Ties resolve to the lowest source row index. A reference can precede or follow the query, so this diagnostic must stay outside online prediction.

## Meaning of the radius

For a nominal analog value $a$, assume an independent measurement error of at most $r|a|$, giving the closed interval $[a-r|a|, a+r|a|]$. Two intervals intersect exactly when

$$
|a-b| \le r(|a|+|b|).
$$

For vectors of analog histories, the first radius at which all coordinates can coincide is

$$
r_* = \max_k \frac{|a_k-b_k|}{|a_k|+|b_k|}.
$$

Two zero values contribute zero. Opposite signs or a single zero contribute one. If the trace has only exact-match columns, the radius for any eligible reference is zero. The reported witness minimizes this radius over all eligible references.

In the example, 3 and 4 can both be observed as $24/7$ at a radius of $1/7$. The two nominal measurements remain distinct. At or above that radius a deterministic rule restricted to the audited inputs cannot guarantee both opposite labels for every admissible perturbation. This statement assumes fixed labels and independent errors. Circuit constraints, correlated noise or additional observables can exclude the common point. The radius does not estimate actual sensor noise or an empirical error rate. A positive radius does not prove that the nominal inputs are indistinguishable.

## Output and limits

The JSON-compatible result reports `rows`, `labels`, `x_errors`, `matched`, `unmatched`, `min_radius`, `max_radius` and `witnesses`. Each witness gives the query `row`, `channel_index`, `false_on`, number of `candidates`, `neighbor_row`, `radius` and `limiting_feature_index`. Indices start at zero and refer to the supplied trace. Multiply a radius by 100 for percent. A missing neighbor gives null indices and radius. An exact match has radius zero and no limiting coordinate. The summary extrema cover only matched queries. With no matches both are null.

The report omits raw measurements, timestamps, group IDs, paths and feature names. Row indices still link back to the input trace. Review the report before sharing.

The scan defaults to at most 250,000 rows and 256 incorrect binary labels. Exceeding either limit raises `ValueError` without subsampling or truncating results. Both limits accept positive integers. Runtime grows with the number of errors times the size of their groups and the feature count. Analog comparisons run in blocks of up to 4,096 candidates. For large datasets, process whole groups separately so each query retains all eligible neighbors.
