"""Tests for the rolling-origin backtest (spec: evaluation)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.backtest import (
    LEAKAGE_FLAG,
    RESULT_COLUMNS,
    append_results,
    backtest,
    check_period,
    flag_leakage,
    mase_scale,
    rolling_forecasts,
    score,
)
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.baselines import Naive, SeasonalNaive
from jena_forecast.models import Forecast, Forecaster

T = config.TARGET_COLUMN
H = config.HORIZONS
# A short evaluation window keeps the tests fast; it starts at the real VAL_START.
START = config.VAL_START
END = config.VAL_START + pd.Timedelta(days=10) - pd.Timedelta(hours=1)


def hourly_frame(end=END, seed=config.SEED):
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=60), end, freq="h")
    rng = np.random.default_rng(seed)
    temp = 10 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 1, len(idx))
    return pd.DataFrame({T: temp, IMPUTED_COLUMN: False}, index=idx)


class Spy(Forecaster):
    """Records what the backtest passes in; forecasts zeros."""

    name = "Spy"

    def __init__(self):
        self.fit_end = None
        self.calls = []

    def fit(self, y_train):
        self.fit_end = y_train.index.max()
        return self

    def predict(self, history, horizon):
        self.calls.append(history.index.max())
        return Forecast(np.zeros(horizon))


# Requirement: Rolling-origin backtest without leakage
# Scenario: Models never see the future
def test_history_ends_at_origin_and_targets_lie_after_it():
    spy = Spy()
    y = hourly_frame()[T]
    fc = rolling_forecasts(spy, y, START, END)
    assert spy.fit_end == config.TRAIN_END
    assert list(fc["origin"].drop_duplicates()) == spy.calls[: fc["origin"].nunique()]
    assert set(spy.calls) == set(fc["origin"])  # history passed at each origin ends at it
    assert (fc["target"] > fc["origin"]).all()
    assert ((fc["target"] - fc["origin"]) == fc["horizon"] * pd.Timedelta(hours=1)).all()


# Scenario: Same target hours at every horizon
def test_every_horizon_scores_all_period_hours():
    fc = rolling_forecasts(SeasonalNaive(), hourly_frame()[T], START, END)
    period = set(pd.date_range(START, END, freq="h"))
    for h in H:
        assert set(fc.loc[fc["horizon"] == h, "target"]) == period
    assert fc["origin"].min() == START - max(H) * pd.Timedelta(hours=1)


def test_data_after_period_is_refused():
    with pytest.raises(ValueError):
        rolling_forecasts(SeasonalNaive(), hourly_frame(end=END + pd.Timedelta(days=1))[T], START, END)


def test_irregular_series_is_refused():
    y = hourly_frame()[T].drop(START + pd.Timedelta(hours=5))
    with pytest.raises(ValueError):
        rolling_forecasts(SeasonalNaive(), y, START, END)


# Requirement: Test year is protected
# Scenario: Tuning run touches 2016
def test_test_period_is_refused_before_fitting():
    spy = Spy()
    with pytest.raises(ValueError):
        backtest([spy], hourly_frame(), START, config.TEST_START)
    assert spy.fit_end is None


def test_check_period_allows_test_only_when_explicit():
    check_period(config.TEST_START, config.TEST_END, allow_test=True)
    with pytest.raises(ValueError):
        check_period(config.TEST_START, config.TEST_END)
    with pytest.raises(ValueError):
        check_period(END, START)


# Requirement: Scoring
def test_score_metrics_by_hand():
    fc = pd.DataFrame({
        "model": "m",
        "horizon": [1, 1, 24],
        "forecast": [1.0, 3.0, 0.0],
        "q10": [0.0, 2.5, np.nan],
        "q90": [2.5, 3.5, np.nan],
        "actual": [2.0, 1.0, 4.0],
    })
    res = score(fc, mase_scale=2.0).set_index("horizon")
    assert list(res.columns) == ["model", "n_origins", "rmse", "mae", "mase", "coverage"]
    assert res.loc[1, "n_origins"] == 2
    assert res.loc[1, "mae"] == pytest.approx(1.5)  # |1-2|, |3-1|
    assert res.loc[1, "rmse"] == pytest.approx(np.sqrt((1 + 4) / 2))
    assert res.loc[1, "mase"] == pytest.approx(1.5 / 2.0)
    assert res.loc[1, "coverage"] == pytest.approx(0.5)  # 2.0 inside [0, 2.5]; 1.0 not in [2.5, 3.5]
    assert res.loc[24, "mae"] == pytest.approx(4.0)
    assert res.loc[24, "rmse"] == pytest.approx(4.0)
    assert np.isnan(res.loc[24, "coverage"])  # point-only forecast: no coverage


def test_coverage_counts_interval_bounds_as_inside():
    fc = pd.DataFrame({"model": "m", "horizon": 1, "forecast": [1.0, 1.0],
                       "q10": [0.0, 0.0], "q90": [2.0, 2.0], "actual": [0.0, 2.0]})
    assert score(fc, 1.0)["coverage"].iloc[0] == 1.0


# Requirement: MASE scale
def test_mase_scale_is_seasonal_naive_mae_on_training_only():
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=9) + pd.Timedelta(hours=1),
                        config.TRAIN_END + pd.Timedelta(days=5), freq="h")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)  # y_t - y_{t-24} = 24
    y[y.index > config.TRAIN_END] = 1e6  # validation values must not matter
    assert mase_scale(y) == pytest.approx(24.0)


def test_mase_scale_skips_imputed_pairs():
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=4) + pd.Timedelta(hours=1),
                        config.TRAIN_END, freq="h")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    imputed = pd.Series(False, index=idx)
    y.iloc[60] = 1000.0
    imputed.iloc[60] = True  # removes the pairs (60-24, 60) and (60, 60+24)
    assert mase_scale(y, imputed) == pytest.approx(24.0)


def test_backtest_reports_all_metrics_and_intervals():
    results, fc = backtest([SeasonalNaive()], hourly_frame(), START, END)
    assert {"n_origins", "rmse", "mae", "mase", "coverage"} <= set(results.columns)
    assert (results["rmse"] >= results["mae"]).all()
    assert results["coverage"].isna().all()  # SeasonalNaive is point-only
    assert {"q10", "q90"} <= set(fc.columns) and fc["q10"].isna().all()
    scale = mase_scale(hourly_frame()[T])
    np.testing.assert_allclose(results["mase"], results["mae"] / scale)


def test_model_must_return_a_forecast_of_full_length():
    class Short(Spy):
        def predict(self, history, horizon):
            return Forecast(np.zeros(horizon - 1))

    class Plain(Spy):
        def predict(self, history, horizon):
            return np.zeros(horizon)

    for bad in (Short(), Plain()):
        with pytest.raises(TypeError):
            rolling_forecasts(bad, hourly_frame()[T], START, END)


# Scenario: Imputed targets are not scored
def test_imputed_targets_are_not_scored():
    df = hourly_frame()
    flagged = pd.date_range(START + pd.Timedelta(hours=10), periods=5, freq="h")
    df.loc[flagged, IMPUTED_COLUMN] = True
    results, fc = backtest([SeasonalNaive()], df, START, END)
    n_hours = len(pd.date_range(START, END, freq="h"))
    assert (results["n_origins"] == n_hours - 5).all()
    assert not fc["target"].isin(flagged).any()


# End-to-end check against an independent calculation.
def test_seasonal_naive_mae_matches_direct_computation():
    df = hourly_frame()
    y = df[T]
    results, _ = backtest([SeasonalNaive()], df, START, END)
    mae = results.set_index("horizon")["mae"]
    period = y.loc[START:END]
    for h in H:
        lag = config.SEASON_LENGTH * int(np.ceil(h / config.SEASON_LENGTH))
        direct = (period - y.shift(lag).loc[START:END]).abs().mean()
        assert mae[h] == pytest.approx(direct)


@pytest.mark.slow
def test_run_backtest_script(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    hourly_frame().to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "VAL_END", END)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "VAL_BACKTEST_CSV", tmp_path / "results" / "val.csv")
    monkeypatch.setattr(config, "VAL_BACKTEST_REPORT", tmp_path / "val.md")
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_backtest.py"
    spec = importlib.util.spec_from_file_location("run_backtest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main() == 0
    saved = {pd.read_parquet(f)["model"].iloc[0]: f for f in config.FORECASTS_DIR.glob("*.parquet")}
    assert set(saved) == set(pd.read_csv(config.RESULTS_CSV)["model"])  # one forecast file per model (evaluation spec)
    out = pd.read_csv(tmp_path / "results" / "val.csv")
    assert set(out["horizon"]) == set(H)
    assert out["model"].nunique() == 5  # naive, seasonal naive, SES, Holt, Holt-Winters
    report = (tmp_path / "val.md").read_text(encoding="utf-8")
    assert "MAE (°C)" in report and "MASE" in report and "coverage" in report
    shared = pd.read_csv(tmp_path / "results.csv")
    assert len(shared) == 5 * len(H)
    assert list(shared.columns) == RESULT_COLUMNS
    es = shared[shared["model"].isin(["SES", "Holt(damped)", "HoltWinters(m=24)"])]
    assert es["coverage"].notna().all()  # exponential smoothing models give intervals


def _metrics(model, mae):
    return pd.DataFrame({"model": model, "horizon": [1, 24], "n_origins": [10, 10],
                         "rmse": mae, "mae": mae, "mase": mae, "coverage": np.nan})


# Requirement: Shared results file
def test_append_results_adds_new_and_replaces_same_run(tmp_path):
    path = tmp_path / "results.csv"
    first = _metrics("A", [1.0, 2.0])
    append_results(first, path, START, END, run_date="2026-01-01")
    other_model = first.assign(model="B")
    append_results(other_model, path, START, END, run_date="2026-01-01")
    rerun = first.assign(mae=[1.5, 2.5])
    out = append_results(rerun, path, START, END, run_date="2026-01-02")

    assert len(out) == 4  # A and B, two horizons each; A's re-run replaced, not duplicated
    a1 = out[(out["model"] == "A") & (out["horizon"] == 1)].iloc[0]
    assert a1["mae"] == 1.5 and a1["run_date"] == "2026-01-02"
    assert (out["period_start"] == str(START)).all()
    assert pd.read_csv(path).shape == out.shape
    assert list(out.columns) == RESULT_COLUMNS


def test_append_results_drops_columns_of_an_older_layout(tmp_path):
    path = tmp_path / "results.csv"
    pd.DataFrame({"model": ["A"], "horizon": [1], "period_start": [str(START)],
                  "period_end": [str(END)], "n_forecasts": [5], "mae": [1.0],
                  "run_date": ["2026-01-01"]}).to_csv(path, index=False)
    out = append_results(_metrics("A", [1.0, 2.0]), path, START, END, run_date="2026-01-02")
    assert list(out.columns) == RESULT_COLUMNS and len(out) == 2
    assert "8760.0" not in path.read_text() and "10.0" not in path.read_text()
    assert pd.read_csv(path)["n_origins"].dtype.kind == "i"


# Requirement: Sanity check against baseline (testing-and-quality spec)
def test_model_far_better_than_naive_is_flagged():
    results = pd.concat([_metrics("Naive", [1.0, 3.0]),
                         _metrics("Honest", [0.6, 2.5]),  # 60 % / 83 % of Naive
                         _metrics("Leaky", [0.4, 2.9])])  # 40 % of Naive at h=1
    with pytest.warns(UserWarning, match="Leaky"):
        out = flag_leakage(results)
    flags = out.groupby("model")["flag"].agg(set)
    assert flags["Leaky"] == {LEAKAGE_FLAG}  # every row of the model is marked
    assert flags["Honest"] == {""} and flags["Naive"] == {""}


def test_leakage_threshold_is_half_of_naive_and_strict():
    assert config.LEAKAGE_MAE_RATIO == 0.5 and config.LEAKAGE_REFERENCE_MODEL == "Naive"
    results = pd.concat([_metrics("Naive", [1.0, 3.0]), _metrics("Edge", [0.5, 1.5])])
    out = flag_leakage(results)  # exactly 50 %: not below, not flagged
    assert (out["flag"] == "").all()


def test_leakage_is_compared_at_the_same_horizon():
    # M's 1 h MAE (0.9) is below half of Naive's 24 h MAE but not of Naive's 1 h MAE, so a
    # same-horizon comparison flags only h=24 (1.4 < 0.5 * 3.0).
    results = pd.concat([_metrics("Naive", [1.0, 3.0]), _metrics("M", [0.9, 1.4])])
    with pytest.warns(UserWarning, match=r"\[24\]"):
        out = flag_leakage(results)
    assert (out.loc[out["model"] == "M", "flag"] == LEAKAGE_FLAG).all()


def test_leakage_check_without_naive_is_marked_not_checked():
    with pytest.warns(UserWarning, match="no Naive"):
        out = flag_leakage(_metrics("A", [0.1, 0.1]))
    assert out["flag"].str.startswith("not checked").all()


def test_results_file_compares_a_later_model_with_naive(tmp_path):
    path = tmp_path / "results.csv"
    append_results(_metrics("Naive", [1.0, 3.0]), path, START, END)
    out = append_results(_metrics("Leaky", [0.2, 3.0]), path, START, END)
    assert (out.loc[out["model"] == "Leaky", "flag"] == LEAKAGE_FLAG).all()
    assert (out.loc[out["model"] == "Naive", "flag"].fillna("") == "").all()


def test_real_naive_is_never_flagged_against_itself():
    results, _ = backtest([Naive(), SeasonalNaive()], hourly_frame(), START, END)
    out = flag_leakage(results)
    assert (out["flag"] == "").all()


# Coarser origin step for expensive tuning runs
# Requirement: Origin step for tuning runs
def test_origin_step_spaces_origins_and_keeps_targets_in_period():
    spy = Spy()
    fc = rolling_forecasts(spy, hourly_frame()[T], START, END, origin_step=168)
    origins = pd.Series(sorted(set(spy.calls)))
    assert (origins.diff().dropna() == pd.Timedelta(hours=168)).all()
    assert origins.iloc[0] == START - max(H) * pd.Timedelta(hours=1)
    assert fc["target"].between(START, END).all()
    assert (fc["target"] > fc["origin"]).all()


def test_origin_step_is_recorded_and_kept_apart_in_results(tmp_path):
    results, _ = backtest([Naive()], hourly_frame(), START, END, origin_step=24)
    assert (results["origin_step"] == 24).all()
    path = tmp_path / "results.csv"
    hourly_results, _ = backtest([Naive()], hourly_frame(), START, END)
    append_results(hourly_results, path, START, END)
    out = append_results(results, path, START, END)
    assert sorted(out["origin_step"].unique()) == [1, 24]  # same model, both runs kept
    assert len(out) == 2 * len(H)


def test_old_results_file_gets_origin_step_one(tmp_path):
    path = tmp_path / "results.csv"
    _metrics("Naive", [1.0, 3.0]).assign(period_start=str(START), period_end=str(END),
                                         run_date="x").to_csv(path, index=False)
    out = append_results(_metrics("A", [1.0, 3.0]).assign(origin_step=168), path, START, END)
    assert set(zip(out["model"], out["origin_step"])) == {("Naive", 1), ("A", 168)}
    # Naive ran with another origin step, so A is not compared with it
    assert out.loc[out["model"] == "A", "flag"].str.startswith("not checked").all()


def test_bad_origin_step_is_refused():
    with pytest.raises(ValueError):
        rolling_forecasts(Spy(), hourly_frame()[T], START, END, origin_step=0)


# Leakage audit on real-sized pipelines: altering the future must not move past forecasts
class Peeker(Forecaster):
    """Deliberately leaky: reads the target 24 h after the origin from a frame it was given."""

    name = "Peeker"

    def __init__(self, data):
        self.y = data[T]

    def fit(self, y_train):
        return self

    def predict(self, history, horizon):
        later = self.y.loc[history.index[-1]:].iloc[1:25]
        return Forecast(np.full(horizon, float(later.mean()) if len(later) else 0.0))


def test_future_perturbation_audit_catches_a_leaky_model():
    from jena_forecast.backtest import future_perturbation_audit

    df = hourly_frame()
    cut = START + pd.Timedelta(days=5)
    out = future_perturbation_audit(lambda d: [Naive(), SeasonalNaive(), Peeker(d)],
                                    df, START, END, cut).set_index("model")
    assert out.loc["Naive", "passed"] and out.loc["SeasonalNaive(m=24)", "passed"]
    assert not out.loc["Peeker", "passed"]
    assert out.loc["Peeker", "max_change"] > 1
    assert (out["n_compared"] > 0).all()


def test_future_perturbation_audit_needs_cut_inside_period():
    from jena_forecast.backtest import future_perturbation_audit

    with pytest.raises(ValueError):
        future_perturbation_audit(lambda d: [Naive()], hourly_frame(), START, END, END)


@pytest.mark.slow  # fits the exponential smoothing models and LightGBM twice
def test_leakage_audit_script(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    df = hourly_frame(end=config.VAL_START + pd.Timedelta(days=30) - pd.Timedelta(hours=1))
    rng = np.random.default_rng(1)
    for c in config.FEATURE_COVARIATES.values():
        df[c] = rng.normal(50, 5, len(df))
    df.to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "LGBM_PARAMS", {"objective": "regression", "n_estimators": 50})
    monkeypatch.setattr(config, "LGBM_STOPPING_FOR_VAL",
                        (config.TRAIN_END - pd.Timedelta(days=10), config.TRAIN_END))
    path = Path(__file__).resolve().parents[1] / "scripts" / "leakage_audit.py"
    spec = importlib.util.spec_from_file_location("leakage_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPORT", tmp_path / "audit.md")
    monkeypatch.setattr(module, "RPT_END", df.index.max())  # the synthetic data ends in January
    monkeypatch.setattr(module, "RPT_CUT", config.VAL_START + pd.Timedelta(days=15))
    monkeypatch.setattr(sys, "argv", ["leakage_audit.py", "--no-chronos"])
    assert module.main() == 0
    text = (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert "| Naive " in text and "LightGBM" in text and "RPT-1 (inputs to the regressor)" in text
