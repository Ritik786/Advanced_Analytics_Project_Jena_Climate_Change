"""Rolling-origin backtest (see openspec/specs/evaluation).

Each model is fitted once on the training period. At every hourly origin t it gets
the target up to and including t and forecasts t+1 ... t+max(horizons). For each
horizon h, the scored targets are exactly the hours of the evaluation period, so
origins start max(horizons) hours before the period. Imputed target hours are
not scored.

Metrics per model and horizon: RMSE, MAE, MASE (MAE divided by the in-sample MAE of
the one-step seasonal naive forecast on the training period), coverage of the
q10-q90 interval (NaN for point-only models) and the number of scored origins.
The leakage check (testing-and-quality spec) flags models that are implausibly
better than Naive.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.models import Forecast, Forecaster

HOUR = pd.Timedelta(hours=1)
METRIC_COLUMNS = ["n_origins", "rmse", "mae", "mase", "coverage"]
LEAKAGE_FLAG = "check for leakage"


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
    (horizon, target) with columns origin, target, horizon, forecast (the median),
    q10, q90 (NaN for point-only models) and actual.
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
        fc = model.predict(y.iloc[: i + 1], max_h)  # history ends at the origin
        if not isinstance(fc, Forecast) or len(fc) != max_h:
            raise TypeError(f"{model.name}.predict must return a Forecast of length {max_h}.")
        for h in horizons:
            target = origin + h * HOUR
            if start <= target <= end:
                q10 = fc.q10[h - 1] if fc.has_intervals else np.nan
                q90 = fc.q90[h - 1] if fc.has_intervals else np.nan
                rows.append((origin, target, h, fc.median[h - 1], q10, q90, values[i + h]))
    return pd.DataFrame(
        rows, columns=["origin", "target", "horizon", "forecast", "q10", "q90", "actual"]
    )


def mase_scale(
    y: pd.Series,
    imputed: pd.Series | None = None,
    season_length: int = config.SEASON_LENGTH,
) -> float:
    """In-sample MAE of the one-step seasonal naive forecast, y_t vs y_{t-m}, on the
    training period only. Pairs where either hour was imputed are left out."""
    y_train = y.loc[: config.TRAIN_END]
    lagged = y_train.shift(freq=season_length * HOUR).reindex(y_train.index)
    err = (y_train - lagged).abs()
    if imputed is not None:
        imp = imputed.loc[: config.TRAIN_END].astype(bool)
        imp_lagged = imp.shift(freq=season_length * HOUR).reindex(imp.index, fill_value=False)
        err = err[~(imp | imp_lagged)]
    err = err.dropna()
    if err.empty or err.mean() == 0:
        raise ValueError("Cannot compute the MASE scale: no usable training pairs.")
    return float(err.mean())


def backtest(
    models: list[Forecaster],
    hourly: pd.DataFrame,
    start: pd.Timestamp = config.VAL_START,
    end: pd.Timestamp = config.VAL_END,
    horizons=config.HORIZONS,
    allow_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model; return (metrics table, all scored forecasts)."""
    check_period(start, end, allow_test)
    data = hourly.loc[:end]
    y = data[config.TARGET_COLUMN]
    imputed = data[IMPUTED_COLUMN] if IMPUTED_COLUMN in data else pd.Series(False, index=data.index)
    scale = mase_scale(y, imputed)

    all_forecasts = []
    for model in models:
        fc = rolling_forecasts(model, y, start, end, horizons)
        fc = fc[~imputed.reindex(fc["target"]).to_numpy()]
        fc.insert(0, "model", model.name)
        all_forecasts.append(fc)
    forecasts = pd.concat(all_forecasts, ignore_index=True)
    return score(forecasts, scale), forecasts


def score(forecasts: pd.DataFrame, mase_scale: float) -> pd.DataFrame:
    """RMSE, MAE, MASE (°C / °C), q10-q90 coverage and scored origins per model and horizon."""
    err = forecasts["forecast"] - forecasts["actual"]
    has_interval = forecasts["q10"].notna() & forecasts["q90"].notna()
    inside = (forecasts["q10"] <= forecasts["actual"]) & (forecasts["actual"] <= forecasts["q90"])
    table = (
        forecasts.assign(
            abs_error=err.abs(),
            sq_error=err**2,
            inside=inside.where(has_interval).astype(float),  # NaN without an interval
        )
        .groupby(["model", "horizon"], sort=True)
        .agg(
            n_origins=("abs_error", "size"),
            mse=("sq_error", "mean"),
            mae=("abs_error", "mean"),
            coverage=("inside", "mean"),
        )
        .reset_index()
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    table["mase"] = table["mae"] / mase_scale
    return table[["model", "horizon", *METRIC_COLUMNS]]


def flag_leakage(
    results: pd.DataFrame,
    ratio: float = config.LEAKAGE_MAE_RATIO,
    reference: str = config.LEAKAGE_REFERENCE_MODEL,
    warn: bool = True,
) -> pd.DataFrame:
    """Add a `flag` column: "check for leakage" for every row of a model whose MAE at
    any horizon is below `ratio` x the reference model's (Naive) MAE at that horizon.

    Rows are compared within one evaluation period (period_start/period_end, if
    present). A period without the reference model is marked "not checked".
    """
    out = results.reset_index(drop=True)  # unique labels, e.g. after pd.concat
    out["flag"] = ""
    keys = [c for c in ("period_start", "period_end") if c in out.columns]
    groups = out.groupby(keys, sort=False).groups.values() if keys else [out.index]
    for idx in groups:
        part = out.loc[idx]
        ref = part.loc[part["model"] == reference].set_index("horizon")["mae"]
        if ref.empty:
            out.loc[idx, "flag"] = f"not checked: no {reference}"
            if warn:
                warnings.warn(f"Leakage check skipped: no {reference} results to compare with.")
            continue
        too_good = part["mae"] < ratio * part["horizon"].map(ref)
        suspects = sorted(set(part.loc[too_good, "model"]))
        for name in suspects:
            if warn:
                bad = part.loc[too_good & (part["model"] == name), "horizon"].tolist()
                warnings.warn(
                    f"{name}: MAE below {ratio:.0%} of {reference} at horizon(s) {bad} "
                    f"- {LEAKAGE_FLAG}."
                )
        out.loc[part.index[part["model"].isin(suspects)], "flag"] = LEAKAGE_FLAG
    return out


def results_markdown(results: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> str:
    table = results.rename(
        columns={"n_origins": "origins", "rmse": "RMSE (°C)", "mae": "MAE (°C)",
                 "mase": "MASE", "coverage": "q10-q90 coverage"}
    )
    return "\n".join(
        [
            "# Backtest results",
            "",
            f"Evaluation period {start} to {end}. Rolling origin every hour; each model "
            f"fitted once on data up to {config.TRAIN_END}; imputed target hours not scored.",
            "MASE = MAE / in-sample MAE of the one-step seasonal naive forecast (m = "
            f"{config.SEASON_LENGTH}) on the training period. Coverage = share of actuals inside "
            f"q10-q90 (nominal {config.QUANTILES[1] - config.QUANTILES[0]:.0%}); empty for "
            "point-only models. A model whose MAE is below "
            f"{config.LEAKAGE_MAE_RATIO:.0%} of {config.LEAKAGE_REFERENCE_MODEL}'s at any "
            f"horizon is flagged \"{LEAKAGE_FLAG}\".",
            "",
            table.to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    )


RESULT_KEYS = ["model", "horizon", "period_start", "period_end"]
RESULT_COLUMNS = [*RESULT_KEYS, *METRIC_COLUMNS, "flag", "run_date"]


def append_results(
    results: pd.DataFrame,
    path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    run_date: str | None = None,
) -> pd.DataFrame:
    """Add backtest results to the shared results CSV and return the whole file.

    A row for the same model, horizon and evaluation period replaces the old one, so
    re-running a backtest updates its results instead of duplicating them. The file
    always has the columns RESULT_COLUMNS; the leakage flag is recomputed per period
    over the merged file, so a model added later is still compared with Naive.
    """
    new = results.assign(
        period_start=str(start),
        period_end=str(end),
        run_date=run_date or pd.Timestamp.now().strftime("%Y-%m-%d"),
    )
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False, na_values=[""])
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=RESULT_KEYS, keep="last")
    else:
        merged = new
    merged = flag_leakage(merged.drop(columns="flag", errors="ignore"), warn=False)
    merged = merged.reindex(columns=RESULT_COLUMNS).reset_index(drop=True)
    for col in ("horizon", "n_origins"):  # stay integers even after merging older layouts
        merged[col] = merged[col].astype("Int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return merged
