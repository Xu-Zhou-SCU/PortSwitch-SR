# Recalibrating the coupled time coefficient

[`portswitch_sr.rotation.recalibrate`](../portswitch_sr/rotation.py) is an **optional offline diagnostic** for the [coupled port model](coupled.md). It asks whether the source reconstructed from consecutive completed electrical samples rotates consistently. It adjusts only the positive time coefficient h. A smaller rotation residual can still introduce switching errors. The default model remains unchanged.

## Use training histories only

Fit and recalibrate on the same training groups. Reserve whole trajectories for evaluation. The input model should be a trusted output of `coupled.fit` or `coupled.compile_model`. Recalibration uses NumPy. Initial fitting requires the optional SciPy dependency.

```python
import json
from portswitch_sr import coupled
from portswitch_sr.rotation import recalibrate

base, fit_audit = coupled.fit(train_history, train_previous, train_time, train_groups)
candidate, audit = recalibrate(base, train_history, train_previous, train_groups)
print(audit["window_count"], audit["initial_h"], audit["calibrated_h"])
print(audit["source_rmse_before"], audit["source_rmse_after"])
print(audit["window_h"], audit["group_medians"])
audit_json = json.dumps(audit, allow_nan=False)

older = coupled.reconstruct_older(candidate, eval_history)
one = coupled.predict(candidate, eval_history, eval_previous, older)
feedback = coupled.feedback(candidate, eval_history, eval_previous[0], older[0])
```

The return value is a deep copy and a JSON-compatible audit. The original model and history arrays remain available for paired checks. Run feedback on one continuous evaluation trajectory at a time. Compare both binary conduction X and full path S with the original fitted model, including newly wrong decisions on previously error-free channels.

Use the [coupled history layout](coupled.md#data-layout). `previous` contains the measured path at the completed sample aligned with `v` and `i`. The estimator reconstructs the preceding path from `v2`, `i2` and the fitted branch laws. It checks lag consistency within each group. The gate arrays are required for the common data format but contribute no terms to the fit. Current target labels are never requested.

## How the estimate is formed

Let q denote modal current, u denote modal voltage minus the fitted damping term Rq, and F denote the fitted one-step source rotation. Subscripts k and k−1 index completed observations. Let Δq be their current difference. For an unchanged path the inferred source e satisfies

```text
(I + F^(-1)) e_k = u_k + u_(k−1) − Δq/h.
```

After a path change, let M be the local two-mode impedance including damping. Two half steps give

```text
(I + hM + F^(−1/2)) e_k = (2I + hM) u_k − Δq/h.
```

Both equations use the two scalar coordinates of the coupled model. Each full fundamental cycle contains consecutive residuals `e_(k+1) − F e_k`. The optimizer differentiates the equations with respect to log h. It performs five Gauss–Newton updates per window, limiting each multiplicative update to the interval [0.5, 2]. The final estimated h is the median of the group medians. A long trajectory therefore cannot dominate the result merely by contributing more cycles.

The window length is the nearest integer number of samples in a cycle. Windows start at each group's first row, never cross group boundaries and exclude incomplete tails. The audit records the tail length for each group, every window estimate, empirical percentiles, median absolute deviations and residual summaries. The reported residual after fitting uses each window's own estimate. The final aggregate can behave differently.

## When the method can fail

- Each group must have contiguous rows and at least one complete cycle with four or more samples. Keep the original sample interval and consistent lag alignment. The function receives no timestamps and cannot independently verify elapsed time.
- The source must approximately follow the fitted rotation within each cycle. Changes in frequency, damping, network conditions or signal quality can bias h. Estimating h while holding all other coefficients fixed cannot identify the physical cause.
- Invalid histories, mismatched reconstructed paths, zero sensitivity, nonfinite calculations or a remaining absolute log update above 10⁻⁶ raise `ValueError`. There is no automatic fallback. Keep the original model available.
- Repeated cycles can make the dispersion deceptively small. The percentiles are empirical summaries. They give no confidence level or guarantee of switching accuracy.

## Development checks

Five previously explored storage-VSC trajectories were excluded one at a time. This standalone API experiment used the full available duration of the other four training trajectories, yielding 328 complete windows per fold. The main symbolic graph uses the first 80% of its training trajectories for fitting. The two protocols have different calibration budgets and their results must be reported separately. The test of initialization sensitivity changed only h before recalibration. All three starts converged to the same coefficient within each fold. Each comparison covered 989,910 port labels, with recorded electrical histories in both replay modes.

| Incoming h | X errors before | X errors after | X fixed | Newly wrong X | Previously clean group-channel pairs kept | S errors after, single step / feedback |
|---|---:|---:|---:|---:|---:|---:|
| Original fit | 0 | 1 | 0 | 1 | 29/30 | 11 / 16 |
| Reduced by 0.1% | 18 | 1 | 17 | 0 | 26/26 | 11 / 16 |
| Increased by 0.1% | 15 | 1 | 15 | 1 | 28/29 | 11 / 16 |

The X counts agree between single-step and feedback replay. The one remaining error was a missed diode conduction. For the perturbed starts the median per-window source mismatch fell from about 8.14×10⁻⁴ to 1.33×10⁻⁶. The nominal fit also reduced this mismatch while losing one correct decision. This is why residual improvement alone cannot justify promotion.

Perturbing the **final** coefficient after recalibration by −0.1% or +0.1% still produced 18 or 15 binary errors. This experiment establishes sensitivity to the initial estimate and shows that drift after calibration remains a risk.

A later exploratory check compared the median of each group’s 10th percentiles, the median of group medians and the median of each group’s 90th percentiles. At the only binary disagreement it kept the gate's binary decision. It reached zero X errors on these same development trajectories. This policy was designed after seeing the disagreement. It is outside the median estimator and needs independent evaluation. Agreement at three sampled values provides no guarantee between those values.

Run the [synthetic tests](../tests/test_rotation.py) from the repository root.

```sh
python -B -m unittest discover -s tests -p "test_rotation.py" -v
```
