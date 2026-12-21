"""Rolling-origin backtest (see openspec/specs/evaluation).

Each model is fitted once on the training period. At every hourly origin t it gets
the target up to and including t and forecasts t+1 ... t+max(horizons). For each
horizon h, the scored targets are exactly the hours of the evaluation period, so
origins start max(horizons) hours before the period. Imputed target hours are
not scored.
"""

from __future__ import annotations

import pandas as pd

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.models import Forecaster

HOUR = pd.Timedelta(hours=1)


def check_period(start: pd.Timestamp, end: pd.Timestamp, allow_test: bool = False) -> None:
    """Refuse an evaluation period that overlaps the test period (unless allowed)."""
    if start > end:
        raise ValueError(f"Evaluation period is empty: {start} > {end}.")
    if not allow_test and end >= config.TEST_START:
        raise ValueError(
            f"Evaluation period {start}..{end} overlaps the test period "
            f"(from {config.TEST_START}); pass allow_test=True only for the final evaluation."
        )


def rolling_forecasts(
    model: Forecaster,
    y: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizons=config.HORIZONS,
) -> pd.DataFrame:
    """Forecasts for every target hour in [start, end] at every horizon.

    `y` must be a regular hourly series covering the training period up to `end`;
    the model is fitted on y up to config.TRAIN_END. Returns one row per
    (horizon, target) with columns origin, target, horizon, forecast, actual.
    """
    if y.index.max() > end:
        raise ValueError("y contains data after the evaluation period; truncate it first.")
    if (y.index.to_series().diff().dropna() != HOUR).any():
        raise ValueError("y must be a regular hourly series.")

    model.fit(y.loc[: config.TRAIN_END])
    max_h = max(horizons)
    values = y.to_numpy()
    index = y.index
    first = index.get_loc(start - max_h * HOUR)
    last = index.get_loc(end - HOUR)

    rows = []
    for i in range(first, last + 1):
        origin = index[i]
        forecast = model.predict(y.iloc[: i + 1], max_h)  # history ends at the origin
        for h in horizons:
            target = origin + h * HOUR
            if start <= target <= end:
                rows.append((origin, target, h, forecast[h - 1], values[i + h]))
    return pd.DataFrame(rows, columns=["origin", "target", "horizon", "forecast", "actual"])


def backtest(
    models: list[Forecaster],
    hourly: pd.DataFrame,
    start: pd.Timestamp = config.VAL_START,
    end: pd.Timestamp = config.VAL_END,
    horizons=config.HORIZONS,
    allow_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model; return (MAE table, all scored forecasts)."""
    check_period(start, end, allow_test)
    data = hourly.loc[:end]
    y = data[config.TARGET_COLUMN]
    imputed = data[IMPUTED_COLUMN] if IMPUTED_COLUMN in data else pd.Series(False, index=data.index)

    all_forecasts = []
    for model in models:
        fc = rolling_forecasts(model, y, start, end, horizons)
        fc = fc[~imputed.reindex(fc["target"]).to_numpy()]
        fc.insert(0, "model", model.name)
        all_forecasts.append(fc)
    forecasts = pd.concat(all_forecasts, ignore_index=True)
    return score(forecasts), forecasts


def score(forecasts: pd.DataFrame) -> pd.DataFrame:
    """MAE (°C) and number of scored forecasts per model and horizon."""
    err = (forecasts["forecast"] - forecasts["actual"]).abs()
    return (
        forecasts.assign(abs_error=err)
        .groupby(["model", "horizon"])
        .agg(n_forecasts=("abs_error", "size"), mae=("abs_error", "mean"))
        .reset_index()
    )


def results_markdown(results: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> str:
    table = results.rename(columns={"n_forecasts": "forecasts scored", "mae": "MAE (°C)"})
    return "\n".join(
        [
            "# Backtest results",
            "",
            f"Evaluation period {start} to {end}. Rolling origin every hour; each model "
            f"fitted once on data up to {config.TRAIN_END}; imputed target hours not scored.",
            "",
            table.to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    )

