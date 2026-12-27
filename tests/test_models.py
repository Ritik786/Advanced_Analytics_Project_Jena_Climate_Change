"""Tests for the forecaster interface and SeasonalNaive (spec: evaluation)."""

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.baselines import SeasonalNaive
from jena_forecast.models import Forecast, Forecaster

M = config.SEASON_LENGTH


def hourly_series(n, start="2014-01-01"):
    return pd.Series(np.arange(n, dtype=float), index=pd.date_range(start, periods=n, freq="h"))


# Requirement: Common forecaster interface
def test_seasonal_naive_implements_interface():
    assert isinstance(SeasonalNaive(), Forecaster)
    with pytest.raises(TypeError):
        Forecaster()  # abstract


# Scenario: Forecast length matches horizon
@pytest.mark.parametrize("horizon", config.HORIZONS)
def test_forecast_length_matches_horizon(horizon):
    fc = SeasonalNaive().fit(hourly_series(500)).predict(hourly_series(500), horizon)
    assert isinstance(fc, Forecast)
    assert len(fc) == len(fc.median) == horizon
    assert np.isfinite(fc.median).all()


# Requirement: Seasonal naive baseline
# Scenario: Forecast repeats the last observed day
@pytest.mark.parametrize("h", config.HORIZONS)
def test_forecast_formula(h):
    history = hourly_series(1000)  # value == position, so the forecast reveals its source
    t = len(history) - 1
    fc = SeasonalNaive().predict(history, max(config.HORIZONS)).median
    assert fc[h - 1] == t + h - M * int(np.ceil(h / M))


def test_forecast_examples_from_spec():
    history = hourly_series(1000)
    t = len(history) - 1
    fc = SeasonalNaive().predict(history, 168).median
    assert fc[0] == t - 23  # h = 1
    assert fc[23] == t  # h = 24
    assert fc[167] == t  # h = 168


def test_source_lag():
    assert SeasonalNaive.source_lag(1) == M - 1
    assert SeasonalNaive.source_lag(M) == 0
    assert SeasonalNaive.source_lag(7 * M) == 0


def test_season_length_comes_from_config():
    assert SeasonalNaive().season_length == config.SEASON_LENGTH == 24


# Scenario: History shorter than one season
def test_short_history_raises():
    with pytest.raises(ValueError):
        SeasonalNaive().predict(hourly_series(M - 1), 1)


# Requirement: Common forecaster interface -- median with optional q10 / q90
def test_point_only_forecast_has_no_intervals():
    fc = Forecast([1.0, 2.0])
    assert not fc.has_intervals and fc.q10 is None and fc.q90 is None
    assert not SeasonalNaive().predict(hourly_series(100), 24).has_intervals


def test_forecast_with_intervals_keeps_all_three():
    fc = Forecast([1.0, 2.0], q10=[0.0, 1.5], q90=[2.0, 2.5])
    assert fc.has_intervals
    np.testing.assert_array_equal(fc.q10, [0.0, 1.5])
    np.testing.assert_array_equal(fc.q90, [2.0, 2.5])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q10": [0.0, 1.0]},  # q90 missing
        {"q10": [0.0], "q90": [2.0]},  # wrong length
        {"q10": [1.5, 1.0], "q90": [2.0, 3.0]},  # q10 > median
        {"q10": [0.0, 1.0], "q90": [0.5, 3.0]},  # q90 < median
        {"q10": [np.nan, 1.0], "q90": [2.0, 3.0]},  # not finite
    ],
)
def test_invalid_intervals_are_refused(kwargs):
    with pytest.raises(ValueError):
        Forecast([1.0, 2.0], **kwargs)


def test_non_finite_median_is_refused():
    with pytest.raises(ValueError):
        Forecast([1.0, np.inf])
