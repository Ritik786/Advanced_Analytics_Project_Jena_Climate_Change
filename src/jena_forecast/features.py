"""Feature tables for the tabular models (LightGBM, SAP RPT-1).

Spec: openspec/specs/feature-engineering/spec.md

One row per forecast origin t. Features use only values known at t: temperature
at t and earlier (lag 0 = the hour ending at t), rolling statistics and covariates
from t - 1 h or earlier, and the calendar of the target time t + h (calendar values
are fixed in advance, so they carry no information about measurements). For direct
forecasting the target of row t is the temperature at t + h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN, freq_to_timedelta

TARGET_COLUMN = "target"
TARGET_TIME_COLUMN = "target_time"


def _check_regular(df: pd.DataFrame) -> None:
    step = freq_to_timedelta(config.FREQUENCY)
    if len(df) > 1 and (df.index.to_series().diff().dropna() != step).any():
        raise ValueError("Features need a regular hourly index (run data preparation first).")


def _lag(series: pd.Series, hours: int) -> pd.Series:
    """Value `hours` earlier, shifted by clock time."""
    return series.shift(hours, freq=config.FREQUENCY).reindex(series.index)


def lag_features(y: pd.Series, lags=config.FEATURE_TARGET_LAGS) -> pd.DataFrame:
    """T_lag_k at t = temperature at t - k hours (T_lag_0 = temperature at the origin t)."""
    return pd.DataFrame({f"T_lag_{k}": _lag(y, k) for k in lags}, index=y.index)


def rolling_features(y: pd.Series, windows=config.FEATURE_ROLLING_WINDOWS) -> pd.DataFrame:
    """Rolling mean / std over the w values from t - w to t - 1 (current value excluded)."""
    past = _lag(y, 1)
    out = {}
    for w in windows:
        roll = past.rolling(w, min_periods=w)
        out[f"T_roll_mean_{w}"] = roll.mean()
        out[f"T_roll_std_{w}"] = roll.std()
    return pd.DataFrame(out, index=y.index)


def calendar_features(index: pd.DatetimeIndex, horizon: int = 0) -> pd.DataFrame:
    """Calendar of the target time (index + horizon hours), aligned to `index`.

    Hour of day and day of year as sine/cosine pairs, plus day of week (0 = Monday).
    """
    when = index + horizon * freq_to_timedelta(config.FREQUENCY)
    hour = 2 * np.pi * when.hour.to_numpy() / config.SEASON_LENGTH
    doy = 2 * np.pi * (when.day_of_year.to_numpy() - 1) / config.DAYS_PER_YEAR
    return pd.DataFrame(
        {
            "hour_sin": np.sin(hour),
            "hour_cos": np.cos(hour),
            "doy_sin": np.sin(doy),
            "doy_cos": np.cos(doy),
            "day_of_week": when.day_of_week.to_numpy(),
        },
        index=index,
    )


def covariate_features(
    df: pd.DataFrame,
    covariates: dict[str, str] = config.FEATURE_COVARIATES,
    lags=config.FEATURE_COVARIATE_LAGS,
) -> pd.DataFrame:
    """Humidity, pressure and wind speed at t - k hours only (never at t itself)."""
    if 0 in lags:
        raise ValueError("Covariates must not be used at the same time step as the target.")
    return pd.DataFrame(
        {f"{short}_lag_{k}": _lag(df[col], k) for short, col in covariates.items() for k in lags},
        index=df.index,
    )


def build_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """All feature columns for every origin in `df` (rows at the start may contain NaN).

    `horizon` is needed because the calendar features describe the target time t + h.
    """
    _check_regular(df)
    y = df[config.TARGET_COLUMN]
    return pd.concat(
        [lag_features(y), rolling_features(y), calendar_features(df.index, horizon),
         covariate_features(df)],
        axis=1,
    )


def direct_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Temperature h hours after each row's timestamp (NaN where it is not in `df`)."""
    return _lag(df[config.TARGET_COLUMN], -horizon).rename(TARGET_COLUMN)


def feature_table(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Training table for direct forecasting at `horizon`.

    Rows are dropped when the target t + h is not in `df` or was imputed, or when a
    feature is still undefined (the first max-lag hours). Pass only the rows a model
    may learn from (e.g. the training split), so targets never cross into later periods.
    """
    features = build_features(df, horizon)
    target = direct_target(df, horizon)
    table = features.assign(**{TARGET_COLUMN: target})
    table.insert(0, TARGET_TIME_COLUMN, table.index + horizon * freq_to_timedelta(config.FREQUENCY))

    keep = table[TARGET_COLUMN].notna() & features.notna().all(axis=1)
    if IMPUTED_COLUMN in df:
        target_imputed = _lag(df[IMPUTED_COLUMN].astype(float), -horizon) == 1
        keep &= ~target_imputed
    return table[keep]


def training_table(hourly: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Feature table built from the training period only (up to config.TRAIN_END)."""
    return feature_table(hourly.loc[: config.TRAIN_END], horizon)
