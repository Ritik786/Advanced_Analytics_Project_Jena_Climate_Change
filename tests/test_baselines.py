"""Tests for jena_forecast.baselines, one block per requirement of the baseline-models spec."""

import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from jena_forecast import baselines, config
from jena_forecast.backtest import backtest
from jena_forecast.baselines import (
    DoubleExpSmoothing,
    Naive,
    SeasonalNaive,
    SingleExpSmoothing,
    TripleExpSmoothing,
    all_baselines,
)
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.models import Forecaster

T = config.TARGET_COLUMN
M = config.SEASON_LENGTH


def daily_series(days=40, trend=0.0, start="2014-11-01"):
    idx = pd.date_range(start, periods=24 * days, freq="h")
    rng = np.random.default_rng(config.SEED)
    t = np.arange(len(idx))
    values = 10 + 4 * np.sin(2 * np.pi * t / 24) + trend * t + rng.normal(0, 0.3, len(idx))
    return pd.Series(values, index=idx)


@pytest.fixture(scope="module")
def y():
    return daily_series()


@pytest.fixture(scope="module")
def fitted(y):
    return {cls: cls().fit(y) for cls in (SingleExpSmoothing, DoubleExpSmoothing, TripleExpSmoothing)}


def test_all_baselines_implement_the_interface():
    models = all_baselines()
    assert len(models) == 5
    assert all(isinstance(m, Forecaster) for m in models)
    assert len({m.name for m in models}) == 5


# --- Requirement: Naive and seasonal naive -----------------------------------
def test_naive_repeats_last_value(y):
    assert (Naive().predict(y, 48).median == y.iloc[-1]).all()


def test_seasonal_naive_repeats_yesterday(y):
    fc = SeasonalNaive().predict(y, 48).median
    last_day = y.to_numpy()[-M:]
    np.testing.assert_array_equal(fc[:24], last_day)  # hours 1-24 = last 24 observed values
    np.testing.assert_array_equal(fc[24:48], last_day)  # hours 25-48 repeat them


# --- Requirement: Single exponential smoothing -------------------------------
def test_ses_forecast_is_flat(fitted, y):
    fc = fitted[SingleExpSmoothing].predict(y, 24).median
    assert np.allclose(fc, fc[0])


def test_ses_alpha_is_estimated_by_maximum_likelihood(fitted, y):
    model = fitted[SingleExpSmoothing]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = ETSModel(pd.Series(y.to_numpy()), error="add").fit(disp=False)
    assert model.alpha == pytest.approx(float(ref.params.iloc[0]))
    assert 0 < model.alpha <= 1
    assert model.beta is None and model.gamma is None


# --- Requirement: Double exponential smoothing (Holt) ------------------------
def test_holt_has_damped_trend(fitted):
    model = fitted[DoubleExpSmoothing]
    assert model.damped and 0 < model.phi < 1
    assert model.beta is not None and model.gamma is None


def test_holt_forecast_increases_on_upward_trend():
    rising = pd.Series(np.arange(500, dtype=float) * 0.5 + np.random.default_rng(1).normal(0, 0.1, 500),
                       index=pd.date_range("2014-01-01", periods=500, freq="h"))
    model = DoubleExpSmoothing().fit(rising)
    fc = model.predict(rising, 24).median
    assert (np.diff(fc) > 0).all()


# --- Requirement: Triple exponential smoothing (Holt-Winters) ----------------
def test_holt_winters_seasonal_period_is_24(fitted):
    model = fitted[TripleExpSmoothing]
    assert model.m == config.SEASON_LENGTH == 24
    assert len(model._init_season) == 24
    assert model.gamma is not None


@pytest.mark.parametrize("cls", [SingleExpSmoothing, DoubleExpSmoothing, TripleExpSmoothing])
def test_state_update_reproduces_statsmodels_fitted_values(fitted, y, cls):
    model = fitted[cls]
    np.testing.assert_allclose(model.one_step_fitted(y), model.fitted_values_, atol=1e-8)


def test_holt_winters_forecast_follows_daily_cycle(fitted, y):
    fc = fitted[TripleExpSmoothing].predict(y, 48).median
    assert np.corrcoef(fc[:24], fc[24:])[0, 1] > 0.99  # same shape each day
    assert fc.max() - fc.min() > 4  # amplitude of the synthetic cycle is 8


# --- Requirement: Efficient refitting ----------------------------------------
def _frame(days=70):
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=days - 10), periods=24 * days, freq="h")
    rng = np.random.default_rng(config.SEED)
    t = np.arange(len(idx))
    temp = 10 + 4 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, len(idx))
    return pd.DataFrame({T: temp, IMPUTED_COLUMN: False}, index=idx)


def test_parameters_stay_fixed_during_the_backtest(monkeypatch):
    calls = {"n": 0}
    real_fit = ETSModel.fit

    def counting_fit(self, *args, **kwargs):
        calls["n"] += 1
        return real_fit(self, *args, **kwargs)

    class Recording(TripleExpSmoothing):
        def fit(self, y_train):
            super().fit(y_train)
            self.params_after_fit = dict(self.params)
            return self

    monkeypatch.setattr(ETSModel, "fit", counting_fit)
    model = Recording()
    end = config.VAL_START + pd.Timedelta(days=3) - pd.Timedelta(hours=1)
    df = _frame(days=30).loc[:end]

    backtest([model], df, config.VAL_START, end)
    assert calls["n"] == 1  # one maximum-likelihood fit on the training period, none per origin
    assert model.params == model.params_after_fit  # alpha, beta, gamma unchanged


@pytest.mark.parametrize("cls", [SingleExpSmoothing, DoubleExpSmoothing, TripleExpSmoothing])
def test_incremental_update_equals_update_from_scratch(fitted, cls):
    model = fitted[cls]
    full = daily_series(days=45)  # continues the training series by 5 days
    for n in range(len(full) - 100, len(full), 7):  # walk forward like the backtest
        incremental = model.predict(full.iloc[:n], 30).median
    fresh = cls()
    fresh.params, fresh._start = model.params, model._start
    fresh._init_level, fresh._init_trend = model._init_level, model._init_trend
    fresh._init_season = model._init_season
    fresh.sigma2 = model.sigma2
    np.testing.assert_allclose(fresh.predict(full.iloc[:n], 30).median, incremental)


def test_cache_is_not_reused_for_a_different_history(fitted, y):
    model = fitted[TripleExpSmoothing]
    a = model.predict(y, 24).median
    shifted = y + 5.0  # same timestamps, different values
    model.predict(shifted.iloc[:-1], 24)
    b = model.predict(shifted, 24).median
    assert not np.allclose(a, b)


@pytest.mark.parametrize("model_cls", [Naive, SeasonalNaive, SingleExpSmoothing,
                                       DoubleExpSmoothing, TripleExpSmoothing])
def test_forecast_uses_nothing_after_the_origin(fitted, y, model_cls):
    model = fitted.get(model_cls) or model_cls().fit(y)
    full = daily_series(days=45)
    origin = len(y) + 24
    fc = model.predict(full.iloc[:origin], 48)
    changed = full.copy()
    changed.iloc[origin:] = 999.0
    again = model.predict(changed.iloc[:origin], 48)
    np.testing.assert_allclose(again.median, fc.median)
    if fc.has_intervals:
        np.testing.assert_allclose(again.q10, fc.q10)
        np.testing.assert_allclose(again.q90, fc.q90)


def test_predict_before_fit_and_wrong_start_are_refused(y):
    with pytest.raises(RuntimeError):
        SingleExpSmoothing().predict(y, 1)
    model = SingleExpSmoothing().fit(y)
    with pytest.raises(ValueError):
        model.predict(y.iloc[5:], 1)


# --- Requirement: Prediction intervals ---------------------------------------
# Scenario: Intervals are ordered
@pytest.mark.parametrize("cls", [SingleExpSmoothing, DoubleExpSmoothing, TripleExpSmoothing])
def test_exponential_smoothing_returns_ordered_q10_q90(fitted, y, cls):
    out = fitted[cls].predict(y, 168)
    assert out.has_intervals
    q10, median, q90 = out.q10, out.median, out.q90
    assert (q10 < median).all() and (median < q90).all()
    width = q90 - q10
    assert (np.diff(width) >= -1e-12).all()  # uncertainty never shrinks with the horizon


@pytest.mark.parametrize("cls", [SingleExpSmoothing, DoubleExpSmoothing, TripleExpSmoothing])
def test_intervals_match_statsmodels(fitted, y, cls):
    """Independent check: statsmodels' own 80 % prediction interval after the training data."""
    model = fitted[cls]
    sm = ETSModel(pd.Series(y.to_numpy()), error="add", trend=model.trend,
                  damped_trend=model.damped, seasonal=model.seasonal,
                  seasonal_periods=model.m if model.seasonal else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.fit(disp=False)
    lo, hi = config.QUANTILES
    frame = res.get_prediction(start=len(y), end=len(y) + 47).summary_frame(alpha=1 - (hi - lo))
    out = model.predict(y, 48)
    np.testing.assert_allclose(out.median, frame["mean"], atol=1e-6)
    np.testing.assert_allclose(out.q10, frame["pi_lower"], atol=1e-6)
    np.testing.assert_allclose(out.q90, frame["pi_upper"], atol=1e-6)


def test_ses_interval_width_by_hand(fitted):
    """SES: var_h = sigma2 * (1 + (h - 1) * alpha^2)."""
    model = fitted[SingleExpSmoothing]
    h = np.arange(1, 25)
    expected = model.sigma2 * (1 + (h - 1) * model.alpha**2)
    np.testing.assert_allclose(model.forecast_variance(24), expected)


def test_holt_winters_interval_jumps_after_one_season(fitted):
    """The gamma term enters the variance at j = m, i.e. from horizon m + 1."""
    model = fitted[TripleExpSmoothing]
    var = model.forecast_variance(M + 2)
    steps = np.diff(var)
    j = np.arange(1, M + 2)
    c = model.alpha + model.beta * j + model.gamma * (j % M == 0)
    np.testing.assert_allclose(steps, model.sigma2 * c**2)


def test_naive_models_are_point_only(y):
    assert not Naive().predict(y, 24).has_intervals
    assert not SeasonalNaive().predict(y, 24).has_intervals


def test_holt_winters_interval_coverage_is_near_nominal_in_backtest():
    df = _frame(days=30)
    end = config.VAL_START + pd.Timedelta(days=5) - pd.Timedelta(hours=1)
    results, _ = backtest([TripleExpSmoothing()], df.loc[:end], config.VAL_START, end)
    nominal = config.QUANTILES[1] - config.QUANTILES[0]
    assert results["coverage"].between(nominal - 0.15, nominal + 0.15).all()


def test_module_names_match_spec():
    assert {"Naive", "SeasonalNaive", "SingleExpSmoothing", "DoubleExpSmoothing",
            "TripleExpSmoothing"} <= set(dir(baselines))
