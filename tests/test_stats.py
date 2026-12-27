"""Tests for the Diebold-Mariano test (spec: evaluation, "Final evaluation report")."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from jena_forecast.stats import diebold_mariano, dm_table, overlap_lags

RNG = np.random.default_rng(42)


def by_hand(e1, e2, k):
    """Textbook DM with HLN correction, written as plain loops."""
    d = [a * a - b * b for a, b in zip(e1, e2)]
    n = len(d)
    mean = sum(d) / n
    def gamma(j):
        return sum((d[t] - mean) * (d[t - j] - mean) for t in range(j, n)) / n
    var = (gamma(0) + 2 * sum(gamma(j) for j in range(1, k))) / n
    stat = mean / math.sqrt(var) * math.sqrt((n + 1 - 2 * k + k * (k - 1) / n) / n)
    return stat, 2 * st.t.sf(abs(stat), n - 1)


# --- Requirement: Final evaluation report (evaluation spec) -----------------------------
# Scenario: Overlapping forecast windows
@pytest.mark.parametrize("h, step, lags", [(1, 24, 0), (24, 24, 0), (168, 24, 6), (24, 1, 23), (168, 168, 0)])
def test_overlap_lags(h, step, lags):
    assert overlap_lags(h, step) - 1 == lags
    e1, e2 = RNG.normal(size=400), RNG.normal(size=400)
    assert diebold_mariano(e1, e2, h, step)["lags"] == lags


@pytest.mark.parametrize("h, step", [(24, 24), (168, 24)])
def test_statistic_and_p_value_match_the_formula(h, step):
    e1, e2 = RNG.normal(0, 1.0, 300), RNG.normal(0, 1.2, 300)
    res = diebold_mariano(e1, e2, h, step)
    stat, p = by_hand(e1, e2, overlap_lags(h, step))
    assert res["dm_stat"] == pytest.approx(stat, rel=1e-10)
    assert res["p_value"] == pytest.approx(p, rel=1e-10)
    assert res["n"] == 300 and res["mean_loss_diff"] == pytest.approx(np.mean(e1**2 - e2**2))


def test_clearly_better_model_is_significant_and_negative():
    truth_err = RNG.normal(0, 0.5, 366)
    res = diebold_mariano(truth_err, RNG.normal(0, 2.0, 366), 24, 24)
    assert res["dm_stat"] < 0 and res["p_value"] < 1e-6


def test_swapping_models_flips_the_sign():
    e1, e2 = RNG.normal(size=200), RNG.normal(0, 1.1, 200)
    a, b = diebold_mariano(e1, e2, 168, 24), diebold_mariano(e2, e1, 168, 24)
    assert a["dm_stat"] == pytest.approx(-b["dm_stat"]) and a["p_value"] == pytest.approx(b["p_value"])


def test_equal_forecasts_give_no_difference():
    e = RNG.normal(size=100)
    res = diebold_mariano(e, e.copy(), 24, 24)
    assert res["dm_stat"] == 0 and res["p_value"] == 1.0


def test_same_accuracy_is_rejected_about_5_percent_of_the_time():
    rng = np.random.default_rng(0)
    rejections = sum(diebold_mariano(rng.normal(size=366), rng.normal(size=366), 24, 24)["p_value"] < 0.05
                     for _ in range(400))
    assert 0.02 < rejections / 400 < 0.09


def test_absolute_loss_and_refusals():
    e1, e2 = RNG.normal(size=50), RNG.normal(size=50)
    assert diebold_mariano(e1, e2, 24, 24, loss="absolute")["mean_loss_diff"] == pytest.approx(
        np.mean(np.abs(e1) - np.abs(e2)))
    with pytest.raises(ValueError):
        diebold_mariano(e1, e2[:-1], 24, 24)
    with pytest.raises(ValueError):
        diebold_mariano(e1[:10], e2[:10], 168, 24)  # too few pairs for 6 lags
    with pytest.raises(ValueError):
        diebold_mariano(e1, e2, 24, 24, loss="pinball")
    with pytest.raises(ValueError):
        overlap_lags(0, 24)


def test_dm_table_pairs_on_common_targets():
    targets = pd.date_range("2016-01-02", periods=60, freq="D")
    actual = RNG.normal(10, 3, 60)
    rows = []
    for name, sd in (("A", 0.5), ("B", 2.0)):
        for h in (24, 168):
            keep = slice(0, 60) if name == "A" else slice(5, 60)  # B lacks the first 5 targets
            f = actual + RNG.normal(0, sd, 60)
            rows.append(pd.DataFrame({"model": name, "horizon": h, "target": targets[keep],
                                      "forecast": f[keep], "actual": actual[keep]}))
    out = dm_table(pd.concat(rows), "A", ["B"], (24, 168), 24)
    assert list(out["horizon"]) == [24, 168] and (out["n"] == 55).all()
    assert (out["rmse_model"] < out["rmse_versus"]).all() and (out["dm_stat"] < 0).all()
    with pytest.raises(ValueError):
        dm_table(pd.concat(rows), "A", ["C"], (24,), 24)
