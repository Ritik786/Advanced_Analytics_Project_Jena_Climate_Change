"""Load, clean and resample the Jena Climate data to an hourly, gap-free series.

Spec: openspec/specs/data-preparation/spec.md

Pipeline (see `prepare`):
    1. load_raw / parse_raw  parse timestamps into a sorted DatetimeIndex (no rows lost)
    2. clean_raw             drop duplicate timestamps (first kept), -9999 -> NaN
    3. check_plausibility    stop with an error on implausible values
    4. to_hourly             aggregate 10-minute readings into hour-ending hourly values
    5. fill_hourly           continuous hourly grid; short gaps (<= 6 h) interpolated,
                             longer gaps filled from one season earlier, flagged, reported
    6. assign_split          label each hour train / val / test

Hourly convention: the value at timestamp t summarises readings in (t - 1h, t].
It is therefore fully known at time t, so using it as a feature at t leaks nothing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from jena_forecast import config

log = logging.getLogger(__name__)

SPLIT_COLUMN = "split"
N_READINGS_COLUMN = "n_readings"
IMPUTED_COLUMN = "imputed"
INDEX_NAME = "timestamp"


class PlausibilityError(ValueError):
    """A cleaned value lies outside its plausible range."""


def freq_to_timedelta(freq: str) -> pd.Timedelta:
    """Convert a pandas frequency string such as 'h' or '10min' to a Timedelta."""
    return pd.to_timedelta(pd.tseries.frequencies.to_offset(freq))


@dataclass
class CleaningStats:
    """Counts collected while cleaning, used for the data-quality report."""

    raw_rows: int = 0
    raw_start: pd.Timestamp | None = None
    raw_end: pd.Timestamp | None = None
    out_of_order_steps: int = 0
    duplicate_rows_dropped: int = 0
    exact_duplicate_rows: int = 0
    sentinel_values: dict[str, int] = field(default_factory=dict)
    missing_before_cleaning: dict[str, int] = field(default_factory=dict)
    clean_rows: int = 0


# --- 1. Load -----------------------------------------------------------------
def parse_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the `Date Time` column into a sorted DatetimeIndex, keeping every row.

    The sort is stable, so rows with the same timestamp stay in file order and
    "first occurrence" keeps its meaning. The number of backward steps in the file
    is stored in `attrs["out_of_order_steps"]`.
    """
    ts = pd.to_datetime(df[config.DATETIME_COLUMN], format=config.DATETIME_FORMAT)
    out = df.drop(columns=config.DATETIME_COLUMN)
    out.index = pd.DatetimeIndex(ts, name=INDEX_NAME)
    out = out.sort_index(kind="stable")
    out.attrs["out_of_order_steps"] = int((ts.diff() < pd.Timedelta(0)).sum())
    return out


def load_raw(path: Path = config.RAW_CSV_PATH) -> pd.DataFrame:
    """Read the raw CSV into a frame with a sorted DatetimeIndex (see parse_raw)."""
    return parse_raw(pd.read_csv(path))


# --- 2. Clean ----------------------------------------------------------------
def clean_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
    """Drop duplicate timestamps (first occurrence kept) and turn -9999 into NaN."""
    stats = CleaningStats(
        raw_rows=len(df),
        raw_start=df.index.min(),
        raw_end=df.index.max(),
        out_of_order_steps=int(df.attrs.get("out_of_order_steps", 0)),
        missing_before_cleaning={c: int(n) for c, n in df.isna().sum().items() if n},
    )
    duplicated = df.index.duplicated(keep="first")
    stats.duplicate_rows_dropped = int(duplicated.sum())
    stats.exact_duplicate_rows = int(df.reset_index().duplicated().sum())
    log.info(
        "Dropped %d rows with duplicate timestamps (%d of them exact copies).",
        stats.duplicate_rows_dropped,
        stats.exact_duplicate_rows,
    )
    out = df[~duplicated].copy()
    out.attrs = {}

    for col in out.columns:
        is_sentinel = out[col] == config.SENTINEL_VALUE
        if is_sentinel.any():
            stats.sentinel_values[col] = int(is_sentinel.sum())
            out.loc[is_sentinel, col] = np.nan

    stats.clean_rows = len(out)
    return out, stats


def check_plausibility(df: pd.DataFrame) -> None:
    """Raise PlausibilityError naming the column and timestamp of the first bad value."""
    for col, (lo, hi) in config.PLAUSIBLE_RANGES.items():
        if col not in df.columns:
            continue
        bad = df[col].notna() & ~df[col].between(lo, hi)
        if bad.any():
            ts = df.index[bad.to_numpy()][0]
            raise PlausibilityError(
                f"Implausible value in '{col}' at {ts}: {df.at[ts, col]} "
                f"(allowed {lo} to {hi}); {int(bad.sum())} value(s) out of range."
            )


def find_gaps(index: pd.DatetimeIndex, expected: str = config.RAW_FREQUENCY) -> pd.DataFrame:
    """List gaps in a sorted index longer than the expected step."""
    step = freq_to_timedelta(expected)
    diffs = index.to_series().diff()
    mask = diffs > step
    return pd.DataFrame(
        {
            "last_before": index[np.flatnonzero(mask.to_numpy()) - 1],
            "first_after": index[mask.to_numpy()],
            "missing_readings": (diffs[mask] / step - 1).astype(int).to_numpy(),
        }
    )


# --- 3. Resample -------------------------------------------------------------
def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 10-minute readings into hour-ending values over (t - 1h, t].

    Most columns are averaged; max. wind speed takes the maximum; wind direction
    is the direction of the mean wind vector (a plain mean of angles is wrong,
    e.g. mean(350, 10) should be 0, not 180). These two exceptions to "hourly
    means" were agreed with the spec owner; the spec text is to be amended.
    """
    resampler = dict(closed="right", label="right")
    wv, wd = config.WIND_SPEED_COLUMN, config.WIND_DIRECTION_COLUMN
    max_wv = config.MAX_WIND_SPEED_COLUMN

    plain = [c for c in df.columns if c not in (wd, max_wv)]
    hourly = df[plain].resample(config.FREQUENCY, **resampler).mean()

    if max_wv in df.columns:
        hourly[max_wv] = df[max_wv].resample(config.FREQUENCY, **resampler).max()

    if wd in df.columns:
        rad = np.deg2rad(df[wd])
        speed = df[wv] if wv in df.columns else 1.0
        u = (speed * np.sin(rad)).resample(config.FREQUENCY, **resampler).mean()
        v = (speed * np.cos(rad)).resample(config.FREQUENCY, **resampler).mean()
        direction = np.rad2deg(np.arctan2(u, v)) % 360
        # All-NaN hours stay NaN; calm hours (zero vector) have no direction -> NaN.
        hourly[wd] = direction.where((u.abs() + v.abs()) > 0)

    counts = df[config.TARGET_COLUMN].resample(config.FREQUENCY, **resampler).count()
    hourly[N_READINGS_COLUMN] = counts.astype("int64")
    return hourly[[c for c in df.columns if c in hourly.columns] + [N_READINGS_COLUMN]]


# --- 4. Fill gaps ------------------------------------------------------------
def nan_runs(values: pd.Series) -> pd.DataFrame:
    """Runs of consecutive NaN: one row per run with start/end position and length."""
    isna = values.isna().to_numpy()
    if not isna.any():
        return pd.DataFrame(columns=["start", "end", "length"], dtype="int64")
    edges = np.diff(np.concatenate([[0], isna.astype(int), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return pd.DataFrame({"start": starts, "end": ends, "length": ends - starts + 1})


def fill_hourly(
    hourly: pd.DataFrame,
    start: pd.Timestamp = config.TRAIN_START,
    end: pd.Timestamp = config.TEST_END,
    max_gap: int = config.MAX_INTERPOLATION_GAP_HOURS,
    season_length: int = config.SEASON_LENGTH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reindex to a continuous hourly grid and fill missing values.

    - gaps of up to `max_gap` hours (with values on both sides): time-based linear
      interpolation;
    - longer gaps: value one season earlier (past data only), repeated through the
      gap; each is returned in the gap table so it can be reported.
    Leading hours without history are dropped; the grid never extends past the last
    observed hour. Returns (filled frame, gap table).
    """
    end = min(end, hourly.index.max())
    grid = pd.date_range(start, end, freq=config.FREQUENCY, name=hourly.index.name)
    out = hourly.reindex(grid)
    value_cols = [c for c in out.columns if c != N_READINGS_COLUMN]
    imputed = out[config.TARGET_COLUMN].isna()

    gap_rows = []
    for col in value_cols:
        series = out[col]
        runs = nan_runs(series)
        interpolated = series.interpolate(method="time", limit_area="inside")
        values = series.to_numpy(copy=True)
        for run in runs.itertuples(index=False):
            inside = run.start > 0 and run.end < len(values) - 1
            short = run.length <= max_gap and inside
            if short:
                values[run.start : run.end + 1] = interpolated.to_numpy()[run.start : run.end + 1]
            else:
                for i in range(run.start, run.end + 1):
                    if i >= season_length and not np.isnan(values[i - season_length]):
                        values[i] = values[i - season_length]
            gap_rows.append(
                {
                    "column": col,
                    "first_hour": grid[run.start],
                    "last_hour": grid[run.end],
                    "hours": int(run.length),
                    "method": "linear interpolation" if short
                    else f"value {season_length} h earlier",
                }
            )
        out[col] = pd.Series(values, index=grid).ffill()

    out[N_READINGS_COLUMN] = out[N_READINGS_COLUMN].fillna(0).astype("int64")
    out[IMPUTED_COLUMN] = imputed
    first_complete = out[value_cols].notna().all(axis=1).idxmax()
    out = out.loc[first_complete:]
    gaps = pd.DataFrame(gap_rows, columns=["column", "first_hour", "last_hour", "hours", "method"])
    gaps = gaps[gaps["last_hour"] >= first_complete].reset_index(drop=True)
    return out, gaps


def long_gaps(gaps: pd.DataFrame, max_gap: int = config.MAX_INTERPOLATION_GAP_HOURS) -> pd.DataFrame:
    """Gaps longer than `max_gap` hours (these are listed in the data-quality report)."""
    return gaps[gaps["hours"] > max_gap].reset_index(drop=True)


# --- 5. Splits ---------------------------------------------------------------
def assign_split(index: pd.DatetimeIndex) -> pd.Series:
    """Label each timestamp 'train', 'val' or 'test' using the config dates."""
    labels = pd.Series(pd.NA, index=index, dtype="string", name=SPLIT_COLUMN)
    labels[(index >= config.TRAIN_START) & (index <= config.TRAIN_END)] = "train"
    labels[(index >= config.VAL_START) & (index <= config.VAL_END)] = "val"
    labels[(index >= config.TEST_START) & (index <= config.TEST_END)] = "test"
    return labels


# --- Validation & pipeline ---------------------------------------------------
def validate_hourly(df: pd.DataFrame) -> list[str]:
    """Return a list of problems with the prepared frame (empty means OK)."""
    problems = []
    idx = df.index
    if not idx.is_monotonic_increasing:
        problems.append("index is not sorted")
    if idx.has_duplicates:
        problems.append("index has duplicate timestamps")
    if len(idx) > 1 and (idx.to_series().diff().dropna() != freq_to_timedelta(config.FREQUENCY)).any():
        problems.append("index is not a regular hourly grid")
    value_cols = df.columns.difference([SPLIT_COLUMN, N_READINGS_COLUMN, IMPUTED_COLUMN])
    if df[value_cols].isna().any().any():
        problems.append("missing values remain")
    if SPLIT_COLUMN in df and df[SPLIT_COLUMN].isna().any():
        problems.append("some hours fall outside every split")
    return problems


# --- Timezone check ----------------------------------------------------------
def last_sunday(year: int, month: int) -> pd.Timestamp:
    """Midnight at the start of the last Sunday of the given month."""
    last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last_day - pd.Timedelta(days=(last_day.weekday() - 6) % 7)


def check_dst_transitions(timestamps: pd.Series) -> pd.DataFrame:
    """Count raw readings in the hour where a DST clock change would happen.

    In local time with DST the hour after DST_SWITCH_HOUR is skipped in March
    (too few readings) and repeated in October (too many / duplicate timestamps).
    Uses the raw, uncleaned timestamps so duplicates are still visible.
    """
    ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    expected = int(pd.Timedelta(hours=1) / freq_to_timedelta(config.RAW_FREQUENCY))
    rows = []
    for year in range(ts.min().year, ts.max().year + 1):
        for month in config.DST_SWITCH_MONTHS:
            start = last_sunday(year, month) + pd.Timedelta(hours=config.DST_SWITCH_HOUR)
            in_hour = ts[(ts > start) & (ts <= start + pd.Timedelta(hours=1))]
            if start < ts.min() or start > ts.max():
                continue
            rows.append(
                {
                    "date": start.date(),
                    "switch": "spring forward" if month == min(config.DST_SWITCH_MONTHS)
                    else "fall back",
                    "readings_in_hour": len(in_hour),
                    "expected": expected,
                    "duplicate_timestamps": int(in_hour.duplicated().sum()),
                }
            )
    return pd.DataFrame(rows)


def timezone_verdict(dst: pd.DataFrame) -> str:
    """'fixed offset', 'local time with DST' or 'inconclusive' from check_dst_transitions."""
    if dst.empty:
        return "inconclusive"
    normal = (dst["readings_in_hour"] == dst["expected"]) & (dst["duplicate_timestamps"] == 0)
    if normal.all():
        return "fixed offset"
    spring = dst[dst["switch"] == "spring forward"]
    fall = dst[dst["switch"] == "fall back"]
    if (spring["readings_in_hour"] < spring["expected"]).all() and (
        (fall["readings_in_hour"] > fall["expected"]) | (fall["duplicate_timestamps"] > 0)
    ).all():
        return "local time with DST"
    return "inconclusive"


@dataclass
class PreparationResult:
    hourly: pd.DataFrame
    stats: CleaningStats
    gaps: pd.DataFrame  # gaps in the raw 10-minute record
    hourly_gaps: pd.DataFrame  # filled hourly gaps per column (fill_hourly)
    dst: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def filled_per_column(self) -> dict[str, int]:
        if self.hourly_gaps.empty:
            return {}
        return {c: int(n) for c, n in self.hourly_gaps.groupby("column")["hours"].sum().items()}


def prepare(raw: pd.DataFrame) -> PreparationResult:
    """Run the full pipeline on a parsed raw frame (see load_raw / parse_raw)."""
    dst = check_dst_transitions(raw.index.to_series())
    clean, stats = clean_raw(raw)
    check_plausibility(clean)
    gaps = find_gaps(clean.index)
    hourly, hourly_gaps = fill_hourly(to_hourly(clean))
    hourly[SPLIT_COLUMN] = assign_split(hourly.index)
    return PreparationResult(hourly, stats, gaps, hourly_gaps, dst)


def split_bounds(hourly: pd.DataFrame) -> pd.DataFrame:
    """First and last timestamp of each split, in time order."""
    b = hourly.reset_index().groupby(SPLIT_COLUMN)[INDEX_NAME].agg(["min", "max"])
    return b.reindex([s for s in ("train", "val", "test") if s in b.index])
