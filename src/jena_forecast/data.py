"""Load, clean and resample the Jena Climate data to an hourly, gap-free series.

Pipeline (see `prepare`):
    1. load_raw          parse timestamps from the raw 10-minute CSV
    2. clean_raw         sort, drop duplicates, sentinel/implausible values -> NaN
    3. to_hourly         aggregate 10-minute readings into hour-ending hourly values
    4. impute_hourly     fill hours with no readings causally (no look-ahead)
    5. assign_split      label each hour train / val / test

Hourly convention: the value at timestamp t summarises readings in (t - 1h, t].
It is therefore fully known at time t, so using it as a feature at t leaks nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from jena_forecast import config

SPLIT_COLUMN = "split"
N_READINGS_COLUMN = "n_readings"
IMPUTED_COLUMN = "imputed"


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
    conflicting_duplicate_timestamps: int = 0
    sentinel_values: dict[str, int] = field(default_factory=dict)
    implausible_values: dict[str, int] = field(default_factory=dict)
    missing_before_cleaning: dict[str, int] = field(default_factory=dict)
    clean_rows: int = 0


# --- 1. Load -----------------------------------------------------------------
def load_raw(path: Path = config.RAW_CSV_PATH) -> pd.DataFrame:
    """Read the raw CSV and parse the timestamp column (kept as a column, unsorted)."""
    df = pd.read_csv(path)
    df[config.DATETIME_COLUMN] = pd.to_datetime(
        df[config.DATETIME_COLUMN], format=config.DATETIME_FORMAT
    )
    return df


# --- 2. Clean ----------------------------------------------------------------
def clean_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
    """Return a sorted, de-duplicated 10-minute frame indexed by timestamp.

    - exact duplicate rows are dropped; if one timestamp has *different* values,
      the first occurrence is kept and the conflict is counted;
    - sentinel values (-9999) and physically implausible values become NaN.
    """
    ts_col = config.DATETIME_COLUMN
    stats = CleaningStats(
        raw_rows=len(df),
        raw_start=df[ts_col].min(),
        raw_end=df[ts_col].max(),
        out_of_order_steps=int((df[ts_col].diff() < pd.Timedelta(0)).sum()),
        missing_before_cleaning={c: int(n) for c, n in df.isna().sum().items() if n},
    )

    deduped = df.drop_duplicates()
    stats.duplicate_rows_dropped = len(df) - len(deduped)
    conflicts = deduped[ts_col].duplicated()
    stats.conflicting_duplicate_timestamps = int(conflicts.sum())
    deduped = deduped[~conflicts]

    out = deduped.sort_values(ts_col).set_index(ts_col)
    out.index.name = "timestamp"

    for col in out.columns:
        is_sentinel = out[col] == config.SENTINEL_VALUE
        if is_sentinel.any():
            stats.sentinel_values[col] = int(is_sentinel.sum())
            out.loc[is_sentinel, col] = np.nan

    for col, (lo, hi) in config.PLAUSIBLE_RANGES.items():
        if col not in out.columns:
            continue
        bad = out[col].notna() & ~out[col].between(lo, hi)
        if bad.any():
            stats.implausible_values[col] = int(bad.sum())
            out.loc[bad, col] = np.nan

    stats.clean_rows = len(out)
    return out, stats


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
    e.g. mean(350, 10) should be 0, not 180).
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


# --- 4. Impute ---------------------------------------------------------------
def impute_hourly(
    hourly: pd.DataFrame,
    start: pd.Timestamp = config.TRAIN_START,
    end: pd.Timestamp = config.TEST_END,
    season_length: int = config.SEASON_LENGTH,
) -> pd.DataFrame:
    """Reindex to a complete hourly grid and fill gaps causally.

    Each missing value at t is filled with the value at t - season_length
    (seasonal naive), applied repeatedly so long gaps are covered; anything still
    missing (no history yet) is forward-filled. Only past values are used, so
    no information crosses forward into later splits. Leading hours with no
    history at all are dropped, and the grid never extends past the last observed hour.
    """
    end = min(end, hourly.index.max())
    grid = pd.date_range(start, end, freq=config.FREQUENCY, name=hourly.index.name)
    out = hourly.reindex(grid)
    value_cols = [c for c in out.columns if c != N_READINGS_COLUMN]

    imputed = out[config.TARGET_COLUMN].isna()
    for col in value_cols:
        series = out[col].to_numpy(copy=True)
        for i in np.flatnonzero(np.isnan(series)):
            if i >= season_length and not np.isnan(series[i - season_length]):
                series[i] = series[i - season_length]
        out[col] = pd.Series(series, index=out.index).ffill()

    out[N_READINGS_COLUMN] = out[N_READINGS_COLUMN].fillna(0).astype("int64")
    out[IMPUTED_COLUMN] = imputed
    first_complete = out[value_cols].notna().all(axis=1).idxmax()
    return out.loc[first_complete:]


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
    gaps: pd.DataFrame
    filled_per_column: dict[str, int]
    dst: pd.DataFrame = field(default_factory=pd.DataFrame)


def prepare(raw: pd.DataFrame) -> PreparationResult:
    """Run the full pipeline on the raw frame."""
    clean, stats = clean_raw(raw)
    gaps = find_gaps(clean.index)
    resampled = to_hourly(clean)
    hourly = impute_hourly(resampled)
    before = resampled.reindex(hourly.index).drop(columns=N_READINGS_COLUMN)
    filled = {c: int(n) for c, n in before.isna().sum().items() if n}
    hourly[SPLIT_COLUMN] = assign_split(hourly.index)
    dst = check_dst_transitions(raw[config.DATETIME_COLUMN])
    return PreparationResult(hourly, stats, gaps, filled, dst)
