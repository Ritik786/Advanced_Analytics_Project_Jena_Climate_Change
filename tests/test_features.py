"""Tests for jena_forecast.features, one block per requirement of the feature-engineering spec."""

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.features import (
    TARGET_COLUMN,
    TARGET_TIME_COLUMN,
    build_features,
    calendar_features,
    covariate_features,
    feature_table,
    lag_features,
    rolling_features,
    training_table,
)

T = config.TARGET_COLUMN
COV = config.FEATURE_COVARIATES


def hourly_frame(start="2014-01-01", hours=24 * 30):
    idx = pd.date_range(start, periods=hours, freq="h", name="timestamp")
    rng = np.random.default_rng(config.SEED)
    df = pd.DataFrame({T: np.arange(hours, dtype=float)}, index=idx)  # value == position
    for col in COV.values():
        df[col] = rng.normal(size=hours)
    df[IMPUTED_COLUMN] = False
    return df


# --- Requirement: Lag features -----------------------------------------------
def test_lag_columns_are_0_to_24_48_168():
    cols = lag_features(hourly_frame()[T]).columns
    assert list(cols) == [f"T_lag_{k}" for k in (0, *range(1, 25), 48, 168)]


@pytest.mark.parametrize("h", config.HORIZONS)
def test_lag_0_equals_temperature_at_the_origin(h):
    df = hourly_frame()
    table = feature_table(df, h)
    for t in table.index[:5]:
        assert table.loc[t, "T_lag_0"] == df.loc[t, T]


def test_lag_0_uses_nothing_after_the_origin():
    df = hourly_frame()
    t = df.index[300]
    later = df.copy()
    later.loc[later.index > t, T] = 999.0  # everything after t changes ...
    assert lag_features(later[T]).loc[t, "T_lag_0"] == df.loc[t, T]  # ... lag 0 does not
    now = df.copy()
    now.loc[t, T] = -50.0  # but it does follow the value at t itself
    assert lag_features(now[T]).loc[t, "T_lag_0"] == -50.0


@pytest.mark.parametrize("k", [1, 24, 48, 168])
def test_lag_k_equals_temperature_k_hours_earlier(k):
    df = hourly_frame()
    lags = lag_features(df[T])
    t = df.index[200]
    assert lags.loc[t, f"T_lag_{k}"] == df.loc[t - pd.Timedelta(hours=k), T]


# --- Requirement: Rolling statistics -----------------------------------------
def test_rolling_window_excludes_current_value():
    df = hourly_frame()
    roll = rolling_features(df[T])
    t = df.index[100]
    window = df[T].loc[t - pd.Timedelta(hours=24): t - pd.Timedelta(hours=1)]
    assert len(window) == 24
    assert roll.loc[t, "T_roll_mean_24"] == pytest.approx(window.mean())
    assert roll.loc[t, "T_roll_std_24"] == pytest.approx(window.std())
    assert roll.loc[t, "T_roll_mean_24"] != pytest.approx(df[T].loc[:t].tail(24).mean())


def test_rolling_168_needs_a_full_week():
    roll = rolling_features(hourly_frame()[T])
    assert roll["T_roll_mean_168"].iloc[:168].isna().all()
    assert roll["T_roll_mean_168"].iloc[168:].notna().all()


# --- Requirement: Calendar features ------------------------------------------
def test_hour_23_and_hour_0_are_neighbours():
    idx = pd.DatetimeIndex(["2014-03-01 23:00", "2014-03-02 00:00", "2014-03-02 12:00"])
    cal = calendar_features(idx)
    p23, p0, p12 = (cal[["hour_sin", "hour_cos"]].iloc[i].to_numpy() for i in range(3))
    assert np.linalg.norm(p23 - p0) < 0.3
    assert np.linalg.norm(p12 - p0) > 1.9


@pytest.mark.parametrize("h", config.HORIZONS)
def test_calendar_describes_the_target_time(h):
    df = hourly_frame()
    table = feature_table(df, h)
    expected = calendar_features(pd.DatetimeIndex(table[TARGET_TIME_COLUMN]))
    for col in expected.columns:
        np.testing.assert_allclose(table[col].to_numpy(), expected[col].to_numpy())


def test_calendar_differs_from_origin_when_hour_changes():
    origin = pd.DatetimeIndex(["2014-03-02 23:00"])  # Sunday 23:00; t + 1 h is Monday 00:00
    at_origin = calendar_features(origin)
    at_target = calendar_features(origin, horizon=1)
    assert at_target.index.equals(origin)  # still aligned to the origin row
    assert at_target["day_of_week"].iloc[0] == 0 and at_origin["day_of_week"].iloc[0] == 6
    assert at_target["hour_cos"].iloc[0] == pytest.approx(1.0)  # hour 0


def test_day_of_year_is_cyclic_and_day_of_week_is_present():
    idx = pd.DatetimeIndex(["2014-12-31", "2015-01-01", "2014-07-02"])
    cal = calendar_features(idx)
    dec31, jan1, jul = (cal[["doy_sin", "doy_cos"]].iloc[i].to_numpy() for i in range(3))
    assert np.linalg.norm(dec31 - jan1) < 0.05
    assert np.linalg.norm(jul - jan1) > 1.9
    assert list(cal["day_of_week"]) == [2, 3, 2]  # Wed, Thu, Wed


# --- Requirement: Lagged covariates only -------------------------------------
def test_covariates_only_at_lags_1_and_24():
    cols = covariate_features(hourly_frame()).columns
    assert list(cols) == [f"{s}_lag_{k}" for s in COV for k in (1, 24)]


def test_no_feature_contains_a_same_time_covariate():
    df = hourly_frame()
    feats = build_features(df, 24)
    for col in COV.values():
        same_time = df[col]
        for feature in feats.columns:
            assert not np.allclose(feats[feature].to_numpy(), same_time.to_numpy(), equal_nan=False)


def test_lag_zero_covariates_are_refused():
    with pytest.raises(ValueError):
        covariate_features(hourly_frame(), lags=(0, 1))


# --- Requirement: Direct multi-horizon targets -------------------------------
@pytest.mark.parametrize("h", config.HORIZONS)
def test_target_is_temperature_h_hours_later(h):
    df = hourly_frame()
    table = feature_table(df, h)
    for t in table.index[:5]:
        assert table.loc[t, TARGET_COLUMN] == df.loc[t + pd.Timedelta(hours=h), T]
        assert table.loc[t, TARGET_TIME_COLUMN] == t + pd.Timedelta(hours=h)


def test_rows_without_valid_target_are_dropped():
    df = hourly_frame()
    table = feature_table(df, 24)
    assert table.index.max() == df.index.max() - pd.Timedelta(hours=24)
    assert table[TARGET_COLUMN].notna().all()
    assert table.notna().all().all()  # warm-up rows with undefined features dropped too
    assert table.index.min() == df.index.min() + pd.Timedelta(hours=168)


def test_rows_with_imputed_target_are_dropped():
    df = hourly_frame()
    imputed_time = df.index[400]
    df.loc[imputed_time, IMPUTED_COLUMN] = True
    table = feature_table(df, 24)
    assert imputed_time - pd.Timedelta(hours=24) not in table.index


def test_training_table_never_reaches_past_training():
    df = hourly_frame(start=config.TRAIN_END - pd.Timedelta(days=20), hours=24 * 40)
    table = training_table(df, 168)
    assert table[TARGET_TIME_COLUMN].max() <= config.TRAIN_END
    assert table.index.max() <= config.TRAIN_END


def test_irregular_index_is_refused():
    df = hourly_frame().drop(pd.Timestamp("2014-01-05 03:00"))
    with pytest.raises(ValueError):
        build_features(df, 24)


# --- Requirement: Complete rows only ------------------------------------------
# Scenario: Warm-up rows are dropped
@pytest.mark.parametrize("h", config.HORIZONS)
def test_first_row_is_168_hours_after_the_start_and_complete(h):
    df = hourly_frame()
    table = feature_table(df, h)
    assert table.index[0] == df.index[0] + pd.Timedelta(hours=168)
    assert table.notna().all().all()


# Scenario: Imputed targets are dropped -- see test_rows_with_imputed_target_are_dropped


# --- Requirement: Leakage test -----------------------------------------------
@pytest.mark.parametrize("h", config.HORIZONS)
def test_future_changes_do_not_affect_past_features(h):
    df = hourly_frame()
    cutoff = df.index[400]
    changed = df.copy()
    changed.loc[changed.index > cutoff, T] = 999.0
    for col in COV.values():
        changed.loc[changed.index > cutoff, col] = 999.0

    before = build_features(df, h).loc[:cutoff]
    after = build_features(changed, h).loc[:cutoff]
    pd.testing.assert_frame_equal(before, after)

    # and the table's features (not its target) are unchanged up to the cut-off
    cols = [c for c in feature_table(df, h).columns if c not in (TARGET_COLUMN, TARGET_TIME_COLUMN)]
    a = feature_table(df, h).loc[:cutoff, cols]
    b = feature_table(changed, h).loc[:cutoff, cols]
    pd.testing.assert_frame_equal(a, b)
