"""Diebold-Mariano test of equal forecast accuracy (spec: evaluation, "Final evaluation report").

Loss differential d_t = L(e1_t) - L(e2_t) with squared-error loss. With origins every
`origin_step` hours, h-hour-ahead forecast errors of neighbouring origins overlap when
h > origin_step, so d_t is treated as MA(k-1) with k = ceil(h / origin_step): its
long-run variance uses autocovariances up to lag k-1. The statistic gets the
Harvey-Leybourne-Newbold (1997) small-sample correction and is compared with a
t distribution with n-1 degrees of freedom (two-sided p-value).

A negative statistic means model 1 has the lower loss.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as st


def overlap_lags(horizon: int, origin_step: int) -> int:
    """k = number of origins whose h-step forecast windows overlap (MA order + 1)."""
    if horizon < 1 or origin_step < 1:
        raise ValueError("horizon and origin_step must be positive.")
    return math.ceil(horizon / origin_step)


def diebold_mariano(e1, e2, horizon: int, origin_step: int = 1, loss: str = "squared") -> dict:
    """DM test of H0: equal expected loss, for paired forecast errors e1, e2."""
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    if e1.shape != e2.shape or e1.ndim != 1:
        raise ValueError("e1 and e2 must be 1-d arrays of the same length.")
    if not (np.isfinite(e1).all() and np.isfinite(e2).all()):
        raise ValueError("Forecast errors must be finite.")
    if loss == "squared":
        d = e1**2 - e2**2
    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"Unknown loss {loss!r}.")
    n = len(d)
    k = overlap_lags(horizon, origin_step)
    if n < 2 * k + 1:
        raise ValueError(f"Too few pairs ({n}) for horizon {horizon} at origin step {origin_step}.")
    dbar = d.mean()
    dc = d - dbar
    gamma = [dc @ dc / n] + [dc[j:] @ dc[:-j] / n for j in range(1, k)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        stat = 0.0 if dbar == 0 else math.copysign(math.inf, dbar)
    else:
        stat = dbar / math.sqrt(var)
    hln = math.sqrt((n + 1 - 2 * k + k * (k - 1) / n) / n)
    stat *= hln
    p = 2 * st.t.sf(abs(stat), df=n - 1) if math.isfinite(stat) else 0.0
    return {"n": n, "lags": k - 1, "mean_loss_diff": float(dbar), "dm_stat": float(stat), "p_value": float(p)}


def dm_table(forecasts: pd.DataFrame, model: str, others, horizons, origin_step: int,
             loss: str = "squared") -> pd.DataFrame:
    """DM tests of `model` against each of `others` at each horizon, on the target hours
    both were scored on. `forecasts` has columns model, horizon, target, forecast, actual."""
    rows = []
    for other in others:
        for h in horizons:
            a = forecasts[(forecasts["model"] == model) & (forecasts["horizon"] == h)]
            b = forecasts[(forecasts["model"] == other) & (forecasts["horizon"] == h)]
            pair = a.merge(b, on="target", suffixes=("_1", "_2")).sort_values("target")
            if pair.empty:
                raise ValueError(f"No common targets for {model} and {other} at {h} h.")
            res = diebold_mariano(pair["forecast_1"] - pair["actual_1"],
                                  pair["forecast_2"] - pair["actual_2"], h, origin_step, loss)
            rmse1 = float(np.sqrt(((pair["forecast_1"] - pair["actual_1"]) ** 2).mean()))
            rmse2 = float(np.sqrt(((pair["forecast_2"] - pair["actual_2"]) ** 2).mean()))
            rows.append({"model": model, "versus": other, "horizon": h, "loss": loss,
                         "rmse_model": rmse1, "rmse_versus": rmse2, **res})
    return pd.DataFrame(rows)
