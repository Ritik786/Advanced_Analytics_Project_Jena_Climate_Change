"""Tests for jena_forecast.data, one block per requirement of the data-preparation spec.

Synthetic data only, so the suite runs without the real CSV.
"""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.data import (
    IMPUTED_COLUMN,
    N_READINGS_COLUMN,
    SPLIT_COLUMN,
    PlausibilityError,
    assign_split,
    check_plausibility,
    clean_raw,
    fill_hourly,
    find_gaps,
    freq_to_timedelta,
    load_raw,
    long_gaps,
    nan_runs,
    parse_raw,
    prepare,
    split_bounds,
    to_hourly,
    validate_hourly,
)

T = config.TARGET_COLUMN
WV, MAXWV, WD = config.WIND_SPEED_COLUMN, config.MAX_WIND_SPEED_COLUMN, config.WIND_DIRECTION_COLUMN
FMT = config.DATETIME_FORMAT


def raw_csv_frame(timestamps, **cols):
    """A frame shaped like the raw CSV: `Date Time` as text in the file format."""
    text = pd.to_datetime(pd.Series(timestamps)).dt.strftime(FMT)
    return pd.DataFrame({config.DATETIME_COLUMN: text.to_numpy(), **cols})


def ten_min(start, periods):
    return pd.date_range(start, periods=periods, freq="10min")


def synthetic_raw(start="2014-12-30 00:10", days=3):
    ts = ten_min(start, 6 * 24 * days)
    n = len(ts)
    return raw_csv_frame(
        ts,
        **{
            T: np.sin(np.arange(n) / 30.0) * 10,
            WV: np.full(n, 2.0),
            MAXWV: np.full(n, 3.0),
            WD: np.full(n, 90.0),
        },
    )


# --- Requirement: Load raw data ----------------------------------------------
def test_load_parses_and_sorts_without_losing_rows(tmp_path):
    ts = ["2009-01-01 00:30", "2009-01-01 00:10", "2009-01-01 00:20", "2009-01-01 00:10"]
    path = tmp_path / "raw.csv"
    raw_csv_frame(ts, **{T: [3.0, 1.0, 2.0, 9.0]}).to_csv(path, index=False)

    df = load_raw(path)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert len(df) == 4  # no rows lost (duplicates are removed later, not here)
    assert list(df[T]) == [1.0, 9.0, 2.0, 3.0]  # stable: duplicates keep file order
    assert df.attrs["out_of_order_steps"] == 2  # 00:30->00:10 and 00:20->00:10


def test_load_uses_config_format():
    df = parse_raw(raw_csv_frame(["2009-03-01 13:20"], **{T: [1.0]}))
    assert df.index[0] == pd.Timestamp("2009-03-01 13:20")  # day.month, not month.day


# --- Requirement: Remove duplicate timestamps --------------------------------
def test_duplicates_keep_first_and_are_logged(caplog):
    ts = ["2009-01-01 00:10", "2009-01-01 00:10", "2009-01-01 00:20", "2009-01-01 00:20"]
    raw = parse_raw(raw_csv_frame(ts, **{T: [1.0, 5.0, 2.0, 2.0]}))
    with caplog.at_level(logging.INFO, logger="jena_forecast.data"):
        df, stats = clean_raw(raw)
    assert list(df[T]) == [1.0, 2.0]  # first of each timestamp kept
    assert not df.index.has_duplicates
    assert stats.duplicate_rows_dropped == 2
    assert stats.exact_duplicate_rows == 1
    assert "Dropped 2 rows with duplicate timestamps" in caplog.text


# --- Requirement: Fix invalid sensor values ----------------------------------
def test_sentinel_becomes_nan_and_never_survives():
    ts = ten_min("2009-01-01 00:10", 3)
    raw = parse_raw(raw_csv_frame(ts, **{T: [1.0, 2.0, 3.0], WV: [1.0, -9999.0, 2.0],
                                          MAXWV: [-9999.0, 2.0, 3.0]}))
    df, stats = clean_raw(raw)
    assert np.isnan(df[WV].iloc[1]) and np.isnan(df[MAXWV].iloc[0])
    assert not (df == config.SENTINEL_VALUE).any().any()
    assert stats.sentinel_values == {WV: 1, MAXWV: 1}


def test_sentinel_is_removed_before_resampling():
    result = prepare(parse_raw(synthetic_raw()).assign(**{WV: lambda d: d[WV].where(
        np.arange(len(d)) != 50, config.SENTINEL_VALUE)}))
    assert result.hourly[WV].min() >= 0  # -9999 never reached an hourly mean


# --- Requirement: Resample to hourly -----------------------------------------
def test_hourly_means_over_hour_ending_window():
    idx = ten_min("2009-01-01 00:10", 7)
    df = pd.DataFrame({T: [1, 2, 3, 4, 5, 6, 100.0]}, index=idx)
    hourly = to_hourly(df)
    assert hourly.loc["2009-01-01 01:00", T] == pytest.approx(3.5)  # mean of 00:10..01:00
    assert hourly.loc["2009-01-01 01:00", N_READINGS_COLUMN] == 6
    assert hourly.loc["2009-01-01 02:00", T] == 100.0


def test_gusts_use_max_and_direction_uses_vector_mean():
    # Agreed deviation from "hourly means" (see data.to_hourly docstring).
    idx = ten_min("2009-01-01 00:10", 6)
    df = pd.DataFrame(
        {T: [0.0] * 6, WV: [1.0] * 6, MAXWV: [1.0, 2.0, 7.0, 3.0, 1.0, 1.0],
         WD: [350.0, 10.0, 350.0, 10.0, 350.0, 10.0]},
        index=idx,
    )
    hourly = to_hourly(df)
    assert hourly[MAXWV].iloc[0] == 7.0
    wd = hourly[WD].iloc[0]
    assert min(wd, 360 - wd) == pytest.approx(0.0, abs=1e-6)  # north, not 180


def test_continuous_hourly_index():
    raw = parse_raw(synthetic_raw())
    raw = raw.drop(raw.index[100:160])  # 10 hours with no readings
    hourly = prepare(raw).hourly
    steps = hourly.index.to_series().diff().dropna()
    assert (steps == pd.Timedelta(hours=1)).all()


# --- Requirement: Fill short gaps only ---------------------------------------
def _hourly_with_gap(gap_start, gap_len, n=96):
    grid = pd.date_range("2014-12-29 00:00", periods=n, freq="h")
    hourly = pd.DataFrame({T: np.arange(n, dtype=float), N_READINGS_COLUMN: 6}, index=grid)
    return grid, hourly.drop(grid[gap_start : gap_start + gap_len])


def test_short_gap_is_linearly_interpolated():
    grid, hourly = _hourly_with_gap(50, 3)
    out, gaps = fill_hourly(hourly, start=grid[0], end=grid[-1])
    assert list(out.loc[grid[50:53], T]) == [50.0, 51.0, 52.0]  # straight line 49 -> 53
    assert gaps.iloc[0]["method"] == "linear interpolation"
    assert long_gaps(gaps).empty
    assert out.loc[grid[50:53], IMPUTED_COLUMN].all()


def test_six_hour_gap_is_still_short():
    grid, hourly = _hourly_with_gap(50, config.MAX_INTERPOLATION_GAP_HOURS)
    _, gaps = fill_hourly(hourly, start=grid[0], end=grid[-1])
    assert long_gaps(gaps).empty


def test_long_gap_is_reported_and_filled_from_one_season_earlier():
    grid, hourly = _hourly_with_gap(50, 7)
    out, gaps = fill_hourly(hourly, start=grid[0], end=grid[-1])
    lg = long_gaps(gaps)
    assert len(lg) == 1
    assert (lg.iloc[0]["first_hour"], lg.iloc[0]["hours"]) == (grid[50], 7)
    assert list(out.loc[grid[50:57], T]) == list(np.arange(26, 33, dtype=float))  # t - 24
    assert out[IMPUTED_COLUMN].sum() == 7


def test_long_gap_is_listed_in_quality_report():
    from jena_forecast.quality import build_report

    raw = parse_raw(synthetic_raw())
    raw = raw.drop(raw.index[200:260])  # 10 hours without readings
    report = build_report(prepare(raw))
    section = report.split(f"### Long gaps (> {config.MAX_INTERPOLATION_GAP_HOURS} h)")[1]
    assert T in section.split("##")[0]


def test_long_gap_fill_never_uses_future_values():
    grid, hourly = _hourly_with_gap(50, 10)
    hourly.loc[grid[60]:, T] = 1000.0  # values after the gap must not leak into it
    out, _ = fill_hourly(hourly, start=grid[0], end=grid[-1])
    assert (out.loc[grid[50:60], T] < 1000).all()


def test_nan_runs():
    runs = nan_runs(pd.Series([1, np.nan, np.nan, 2, np.nan]))
    assert runs.to_dict("list") == {"start": [1, 4], "end": [2, 4], "length": [2, 1]}


def test_leading_hours_without_history_are_dropped():
    grid = pd.date_range("2009-01-01 01:00", periods=5, freq="h")
    hourly = pd.DataFrame({T: [1.0] * 5, N_READINGS_COLUMN: 6}, index=grid)
    out, _ = fill_hourly(hourly, start=pd.Timestamp("2009-01-01 00:00"), end=grid[-1])
    assert out.index[0] == grid[0]


# --- Requirement: Plausibility checks ----------------------------------------
def test_implausible_temperature_stops_pipeline_naming_column_and_time():
    raw = parse_raw(synthetic_raw())
    bad_time = raw.index[40]
    raw.loc[bad_time, T] = 55.0
    with pytest.raises(PlausibilityError) as err:
        prepare(raw)
    assert T in str(err.value) and str(bad_time) in str(err.value)


def test_negative_wind_speed_stops_pipeline():
    df = pd.DataFrame({T: [1.0, 2.0], WV: [1.0, -0.5]}, index=ten_min("2009-01-01 00:10", 2))
    with pytest.raises(PlausibilityError, match="wv"):
        check_plausibility(df)


def test_plausibility_bounds_are_inclusive_and_ignore_nan():
    df = pd.DataFrame({T: [-30.0, 40.0, np.nan], WV: [0.0, np.nan, 1.0]},
                      index=ten_min("2009-01-01 00:10", 3))
    check_plausibility(df)  # no error


# --- Requirement: Time-ordered split -----------------------------------------
def test_assign_split_follows_config_dates():
    idx = pd.DatetimeIndex(
        ["2009-06-01", "2014-12-31 23:00", "2015-01-01 00:00", "2015-12-31 23:00",
         "2016-01-01 00:00", "2016-12-31 23:00", "2017-01-01 00:00"]
    )
    labels = assign_split(idx)
    assert list(labels.iloc[:6]) == ["train", "train", "val", "val", "test", "test"]
    assert pd.isna(labels.iloc[6])


def test_splits_do_not_overlap_and_keep_time_order():
    grid = pd.date_range(config.TRAIN_END - pd.Timedelta(days=2),
                         config.TEST_START + pd.Timedelta(days=2), freq="h")
    hourly = pd.DataFrame({T: 0.0}, index=grid.rename("timestamp"))
    hourly[SPLIT_COLUMN] = assign_split(hourly.index)
    b = split_bounds(hourly)
    assert b.loc["train", "max"] < b.loc["val", "min"]
    assert b.loc["val", "max"] < b.loc["test", "min"]
    assert hourly.index.is_monotonic_increasing  # not shuffled


# --- Requirement: Save processed data ----------------------------------------
def _load_prepare_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("prepare_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_rerun_gives_identical_files(tmp_path, monkeypatch):
    raw_path = tmp_path / "raw.csv"
    synthetic_raw().to_csv(raw_path, index=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "RAW_CSV_PATH", raw_path)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", tmp_path / "processed" / "hourly.parquet")
    monkeypatch.setattr(config, "DATA_QUALITY_REPORT_PATH", tmp_path / "data_quality.md")
    monkeypatch.setattr(config, "TEST_END", pd.Timestamp("2015-01-01 23:00"))
    script = _load_prepare_script()

    script.main()
    first = (config.HOURLY_DATA_PATH.read_bytes(), config.DATA_QUALITY_REPORT_PATH.read_bytes())
    script.main()
    second = (config.HOURLY_DATA_PATH.read_bytes(), config.DATA_QUALITY_REPORT_PATH.read_bytes())
    assert first == second


def test_quality_report_lists_required_items():
    from jena_forecast.quality import build_report

    raw = parse_raw(synthetic_raw())
    report = build_report(prepare(raw))
    for item in ("rows of 10-minute readings", "Rows after cleaning", "duplicate timestamp",
                 f"Sentinel `{config.SENTINEL_VALUE:g}`", "Short gaps", "Long gaps"):
        assert item in report


# --- helpers -----------------------------------------------------------------
def test_find_gaps_reports_missing_readings():
    idx = pd.DatetimeIndex(["2009-01-01 00:10", "2009-01-01 00:20", "2009-01-01 01:00"])
    gaps = find_gaps(idx)
    assert len(gaps) == 1
    assert gaps["missing_readings"].iloc[0] == 3


def test_validate_hourly_flags_problems():
    idx = pd.DatetimeIndex(["2009-01-01 01:00", "2009-01-01 03:00"])
    df = pd.DataFrame({T: [1.0, np.nan], SPLIT_COLUMN: ["train", "train"]}, index=idx)
    problems = validate_hourly(df)
    assert "index is not a regular hourly grid" in problems
    assert "missing values remain" in problems


def test_freq_to_timedelta():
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
