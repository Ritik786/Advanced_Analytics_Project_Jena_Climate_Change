"""Tests for the preparation pipeline in jena_forecast.data (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.data import (
    IMPUTED_COLUMN,
    N_READINGS_COLUMN,
    SPLIT_COLUMN,
    assign_split,
    clean_raw,
    find_gaps,
    impute_hourly,
    prepare,
    to_hourly,
    validate_hourly,
)

T = config.TARGET_COLUMN
WV, MAXWV, WD = config.WIND_SPEED_COLUMN, config.MAX_WIND_SPEED_COLUMN, config.WIND_DIRECTION_COLUMN


def raw_frame(timestamps, **cols):
    df = pd.DataFrame({config.DATETIME_COLUMN: pd.to_datetime(timestamps), **cols})
    return df


def ten_min(start, periods):
    return pd.date_range(start, periods=periods, freq="10min")


# --- clean_raw ---------------------------------------------------------------
def test_clean_raw_drops_exact_duplicates_and_sorts():
    ts = ["2009-01-01 00:20", "2009-01-01 00:10", "2009-01-01 00:20"]
    df, stats = clean_raw(raw_frame(ts, **{T: [2.0, 1.0, 2.0]}))
    assert list(df[T]) == [1.0, 2.0]
    assert df.index.is_monotonic_increasing
    assert stats.duplicate_rows_dropped == 1
    assert stats.out_of_order_steps == 1


def test_clean_raw_keeps_first_of_conflicting_duplicates():
    ts = ["2009-01-01 00:10", "2009-01-01 00:10"]
    df, stats = clean_raw(raw_frame(ts, **{T: [1.0, 5.0]}))
    assert list(df[T]) == [1.0]
    assert stats.conflicting_duplicate_timestamps == 1


def test_clean_raw_turns_sentinels_and_implausible_values_into_nan():
    ts = ten_min("2009-01-01 00:10", 3)
    df, stats = clean_raw(raw_frame(ts, **{T: [1.0, 99.0, 2.0], WV: [1.0, -9999.0, 2.0]}))
    assert np.isnan(df[WV].iloc[1])
    assert np.isnan(df[T].iloc[1])
    assert stats.sentinel_values == {WV: 1}
    assert stats.implausible_values == {T: 1}


# --- find_gaps ---------------------------------------------------------------
def test_find_gaps_reports_missing_readings():
    idx = pd.DatetimeIndex(["2009-01-01 00:10", "2009-01-01 00:20", "2009-01-01 01:00"])
    gaps = find_gaps(idx)
    assert len(gaps) == 1
    assert gaps["last_before"].iloc[0] == pd.Timestamp("2009-01-01 00:20")
    assert gaps["missing_readings"].iloc[0] == 3


# --- to_hourly ---------------------------------------------------------------
def test_to_hourly_is_hour_ending_and_never_uses_later_readings():
    # Readings 00:10..01:00 belong to the hour labelled 01:00; 01:10 belongs to 02:00.
    idx = ten_min("2009-01-01 00:10", 7)
    df = pd.DataFrame({T: [1, 1, 1, 1, 1, 1, 100.0]}, index=idx)
    hourly = to_hourly(df)
    assert hourly.loc["2009-01-01 01:00", T] == 1.0
    assert hourly.loc["2009-01-01 01:00", N_READINGS_COLUMN] == 6
    assert hourly.loc["2009-01-01 02:00", T] == 100.0


def test_to_hourly_uses_max_for_gusts_and_vector_mean_for_direction():
    idx = ten_min("2009-01-01 00:10", 6)
    df = pd.DataFrame(
        {
            T: [0.0] * 6,
            WV: [1.0] * 6,
            MAXWV: [1.0, 2.0, 7.0, 3.0, 1.0, 1.0],
            WD: [350.0, 10.0, 350.0, 10.0, 350.0, 10.0],
        },
        index=idx,
    )
    hourly = to_hourly(df)
    assert hourly[MAXWV].iloc[0] == 7.0
    wd = hourly[WD].iloc[0]
    assert min(wd, 360 - wd) == pytest.approx(0.0, abs=1e-6)  # north, not 180


# --- impute_hourly -----------------------------------------------------------
def test_impute_hourly_fills_gaps_with_value_one_season_earlier():
    grid = pd.date_range("2009-01-01 00:00", periods=72, freq="h")
    values = np.arange(72, dtype=float)
    hourly = pd.DataFrame({T: values, N_READINGS_COLUMN: 6}, index=grid)
    hourly = hourly.drop(grid[50:53])  # 3 hours missing on day 3

    out = impute_hourly(hourly, start=grid[0], end=grid[-1], season_length=24)

    assert len(out) == 72
    assert list(out.loc[grid[50:53], T]) == [26.0, 27.0, 28.0]
    assert out[IMPUTED_COLUMN].sum() == 3
    assert (out.loc[grid[50:53], N_READINGS_COLUMN] == 0).all()


def test_impute_hourly_never_uses_future_values():
    grid = pd.date_range("2009-01-01 00:00", periods=10, freq="h")
    hourly = pd.DataFrame({T: [5.0] * 10, N_READINGS_COLUMN: 6}, index=grid)
    hourly.loc[grid[3], T] = np.nan
    hourly.loc[grid[4]:, T] = 1000.0  # future values must not influence the fill
    out = impute_hourly(hourly, start=grid[0], end=grid[-1], season_length=24)
    assert out.loc[grid[3], T] == 5.0  # forward-filled from the past


def test_impute_hourly_drops_leading_hours_without_history():
    grid = pd.date_range("2009-01-01 01:00", periods=5, freq="h")
    hourly = pd.DataFrame({T: [1.0] * 5, N_READINGS_COLUMN: 6}, index=grid)
    out = impute_hourly(hourly, start=pd.Timestamp("2009-01-01 00:00"), end=grid[-1])
    assert out.index[0] == grid[0]


# --- assign_split ------------------------------------------------------------
def test_assign_split_follows_config_years():
    idx = pd.DatetimeIndex(
        ["2009-06-01", "2014-12-31 23:00", "2015-01-01 00:00", "2015-12-31 23:00",
         "2016-01-01 00:00", "2016-12-31 23:00", "2017-01-01 00:00"]
    )
    labels = assign_split(idx)
    assert list(labels.iloc[:6]) == ["train", "train", "val", "val", "test", "test"]
    assert pd.isna(labels.iloc[6])


# --- validate_hourly / prepare -----------------------------------------------
def test_validate_hourly_flags_problems():
    idx = pd.DatetimeIndex(["2009-01-01 01:00", "2009-01-01 03:00"])
    df = pd.DataFrame({T: [1.0, np.nan], SPLIT_COLUMN: ["train", "train"]}, index=idx)
    problems = validate_hourly(df)
    assert "index is not a regular hourly grid" in problems
    assert "missing values remain" in problems


def test_prepare_end_to_end_on_synthetic_raw():
    ts = ten_min("2014-12-30 00:10", 6 * 72)  # three days across the train/val boundary
    n = len(ts)
    raw = raw_frame(
        ts,
        **{
            T: np.sin(np.arange(n) / 30.0) * 10,
            WV: np.full(n, 2.0),
            MAXWV: np.full(n, 3.0),
            WD: np.full(n, 90.0),
        },
    )
    raw = raw.drop(index=range(200, 220))  # a gap of 20 readings
    raw = pd.concat([raw, raw.iloc[:5]])  # duplicated rows at the end

    result = prepare(raw)

    assert result.stats.duplicate_rows_dropped == 5
    assert len(result.gaps) == 1
    assert validate_hourly(result.hourly.loc["2014-12-30 01:00":"2015-01-02 00:00"]) == []
    assert set(result.hourly[SPLIT_COLUMN].dropna()) == {"train", "val"}


def test_freq_to_timedelta():
    from jena_forecast.data import freq_to_timedelta

    assert freq_to_timedelta("h") == pd.Timedelta(hours=1)
    assert freq_to_timedelta("10min") == pd.Timedelta(minutes=10)


# --- timezone / DST check ----------------------------------------------------
def test_last_sunday():
    from jena_forecast.data import last_sunday

    assert last_sunday(2009, 3) == pd.Timestamp("2009-03-29")
    assert last_sunday(2016, 10) == pd.Timestamp("2016-10-30")
    assert last_sunday(2010, 10) == pd.Timestamp("2010-10-31")  # month ends on a Sunday


def _year_of_10min(year):
    return pd.Series(pd.date_range(f"{year}-01-01 00:10", f"{year}-12-31 23:50", freq="10min"))


def test_dst_check_detects_fixed_offset():
    from jena_forecast.data import check_dst_transitions, timezone_verdict

    dst = check_dst_transitions(_year_of_10min(2012))
    assert list(dst["switch"]) == ["spring forward", "fall back"]
    assert (dst["readings_in_hour"] == 6).all()
    assert timezone_verdict(dst) == "fixed offset"


def test_dst_check_detects_local_time_with_dst():
    from jena_forecast.data import check_dst_transitions, timezone_verdict

    ts = _year_of_10min(2012)
    spring = pd.Timestamp("2012-03-25 02:00")
    fall = pd.Timestamp("2012-10-28 02:00")
    ts = ts[~((ts > spring) & (ts < spring + pd.Timedelta(hours=1)))]  # skipped hour
    repeated = ts[(ts > fall) & (ts <= fall + pd.Timedelta(hours=1))]
    ts = pd.concat([ts, repeated])  # repeated hour
    dst = check_dst_transitions(ts)
    assert dst.loc[dst["switch"] == "spring forward", "readings_in_hour"].item() < 6
    assert dst.loc[dst["switch"] == "fall back", "duplicate_timestamps"].item() == 6
    assert timezone_verdict(dst) == "local time with DST"


def test_dst_check_inconclusive_when_mixed_or_empty():
    from jena_forecast.data import check_dst_transitions, timezone_verdict

    ts = _year_of_10min(2012)
    fall = pd.Timestamp("2012-10-28 02:00")
    ts = pd.concat([ts, ts[(ts > fall) & (ts <= fall + pd.Timedelta(hours=1))]])  # only autumn odd
    assert timezone_verdict(check_dst_transitions(ts)) == "inconclusive"
    assert timezone_verdict(pd.DataFrame()) == "inconclusive"
