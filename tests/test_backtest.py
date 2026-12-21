"""Tests for the rolling-origin backtest (spec: evaluation)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.backtest import backtest, check_period, rolling_forecasts, score
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.models import Forecaster, SeasonalNaive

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
        return np.zeros(horizon)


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
def test_score_mae_by_hand():
    fc = pd.DataFrame(
        {"model": "m", "horizon": [1, 1, 24], "forecast": [1.0, 3.0, 0.0], "actual": [2.0, 1.0, 4.0]}
    )
    res = score(fc).set_index("horizon")
    assert res.loc[1, "mae"] == pytest.approx(1.5)
    assert res.loc[1, "n_forecasts"] == 2
    assert res.loc[24, "mae"] == pytest.approx(4.0)


# Scenario: Imputed targets are not scored
def test_imputed_targets_are_not_scored():
    df = hourly_frame()
    flagged = pd.date_range(START + pd.Timedelta(hours=10), periods=5, freq="h")
    df.loc[flagged, IMPUTED_COLUMN] = True
    results, fc = backtest([SeasonalNaive()], df, START, END)
    n_hours = len(pd.date_range(START, END, freq="h"))
    assert (results["n_forecasts"] == n_hours - 5).all()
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


def test_run_backtest_script(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    hourly_frame().to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "VAL_END", END)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "VAL_BACKTEST_CSV", tmp_path / "results" / "val.csv")
    monkeypatch.setattr(config, "VAL_BACKTEST_REPORT", tmp_path / "val.md")

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_backtest.py"
    spec = importlib.util.spec_from_file_location("run_backtest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main() == 0
    out = pd.read_csv(tmp_path / "results" / "val.csv")
    assert sorted(out["horizon"]) == sorted(H)
    assert "MAE (°C)" in (tmp_path / "val.md").read_text(encoding="utf-8")
