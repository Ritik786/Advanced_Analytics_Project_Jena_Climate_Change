"""Rolling-origin backtest (see openspec/specs/evaluation).

Each model is fitted once on the training period. At every hourly origin t it gets
the target up to and including t and forecasts t+1 ... t+max(horizons). For each
horizon h, the scored targets are exactly the hours of the evaluation period, so
origins start max(horizons) hours before the period. Imputed target hours are
not scored. Expensive tuning runs may use a coarser `origin_step` (e.g. 168 h);
then each horizon scores the period hours its origins reach, and the step is
recorded with the results. Models that declare `covariates` also get those
columns up to and including the origin.

Metrics per model and horizon: RMSE, MAE, MASE (MAE divided by the in-sample MAE of
the one-step seasonal naive forecast on the training period), coverage of the
q10-q90 interval (NaN for point-only models) and the number of scored origins.
The leakage check (testing-and-quality spec) flags models that are implausibly
better than Naive.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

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
    origin_step: int = 1,
    covariates: pd.DataFrame | None = None,
    fit_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Forecasts for the target hours in [start, end] at every horizon.

    `y` must be a regular hourly series covering the training period up to `end`;
    the model is fitted on y up to `fit_end` (default config.TRAIN_END), which must lie
    before the evaluation period (no scored target is ever fitted on). Origins run from
    start - max(horizons) to end - 1 h every `origin_step` hours. `covariates`
    (same index as y) is needed when the model declares covariates. Returns one row
    per (horizon, target) with columns origin, target, horizon, forecast (the
    median), q10, q90 (NaN for point-only models) and actual.
    """
    if y.index.max() > end:
        raise ValueError("y contains data after the evaluation period; truncate it first.")
    if (y.index.to_series().diff().dropna() != HOUR).any():
        raise ValueError("y must be a regular hourly series.")
    if origin_step < 1:
        raise ValueError("origin_step must be at least 1 hour.")
    fit_end = config.TRAIN_END if fit_end is None else pd.Timestamp(fit_end)
    if fit_end >= start:
        raise ValueError(f"{model.name}: fit end {fit_end} is inside the evaluation period.")
    cov = None
    if model.covariates:
        if covariates is None or not covariates.index.equals(y.index):
            raise ValueError(f"{model.name} needs covariates aligned with y.")
        cov = covariates[list(model.covariates)]

    if cov is None:
        model.fit(y.loc[:fit_end])
    else:
        model.fit(y.loc[:fit_end], past_covariates=cov.loc[:fit_end])
    max_h = max(horizons)
    values = y.to_numpy()
    index = y.index
    first = index.get_loc(start - max_h * HOUR)
    last = index.get_loc(end - HOUR)

    rows = []
    for i in range(first, last + 1, origin_step):
        origin = index[i]
        if cov is None:
            fc = model.predict(y.iloc[: i + 1], max_h)  # history ends at the origin
        else:
            fc = model.predict(y.iloc[: i + 1], max_h, past_covariates=cov.iloc[: i + 1])
        if not isinstance(fc, Forecast) or len(fc) != max_h:
            raise TypeError(f"{model.name}.predict must return a Forecast of length {max_h}.")
        for h in horizons:
            target = origin + h * HOUR
            if start <= target <= end:
                if np.isnan(fc.median[h - 1]):
                    raise ValueError(f"{model.name} gave no forecast for horizon {h}.")
                q10 = fc.q10[h - 1] if fc.has_intervals else np.nan
                q90 = fc.q90[h - 1] if fc.has_intervals else np.nan
                rows.append((origin, target, h, fc.median[h - 1], q10, q90, values[i + h]))
    return pd.DataFrame(
        rows, columns=["origin", "target", "horizon", "forecast", "q10", "q90", "actual"]
    )


def forecast_path(model: Forecaster, hourly: pd.DataFrame, origin: pd.Timestamp,
                  horizon: int = max(config.HORIZONS)) -> pd.DataFrame:
    """Forecast of an already fitted model from one origin for hours 1..horizon, with the
    history (and covariates) up to the origin only, like `rolling_forecasts`. Hours a
    direct model does not forecast are NaN. Columns: model, origin, horizon, target,
    forecast, q10, q90, actual (NaN where the data ends)."""
    hist = hourly.loc[:origin]
    if hist.index[-1] != origin:
        raise ValueError(f"No data at the origin {origin}.")
    y = hist[config.TARGET_COLUMN]
    if model.covariates:
        fc = model.predict(y, horizon, past_covariates=hist[list(model.covariates)])
    else:
        fc = model.predict(y, horizon)
    targets = pd.date_range(origin + HOUR, periods=horizon, freq="h")
    return pd.DataFrame({
        "model": model.name, "origin": origin, "horizon": np.arange(1, horizon + 1), "target": targets,
        "forecast": fc.median,
        "q10": fc.q10 if fc.has_intervals else np.nan,
        "q90": fc.q90 if fc.has_intervals else np.nan,
        "actual": hourly[config.TARGET_COLUMN].reindex(targets).to_numpy(),
    })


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
    origin_step: int = 1,
    fit_ends: dict[str, pd.Timestamp] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model; return (metrics table, all scored forecasts).

    `fit_ends` maps a model name to a later fit end than config.TRAIN_END (the test run
    refits the smoothing parameters on 2009-2015, config.ES_FIT_END_FOR_TEST)."""
    check_period(start, end, allow_test)
    data = hourly.loc[:end]
    y = data[config.TARGET_COLUMN]
    imputed = data[IMPUTED_COLUMN] if IMPUTED_COLUMN in data else pd.Series(False, index=data.index)
    scale = mase_scale(y, imputed)

    all_forecasts = []
    for model in models:
        cov_cols = [c for c in model.covariates if c in data.columns]
        if len(cov_cols) != len(model.covariates):
            raise ValueError(f"{model.name}: covariates {model.covariates} not all in the data.")
        cov = data[cov_cols] if cov_cols else None
        fit_end = (fit_ends or {}).get(model.name)
        fc = rolling_forecasts(model, y, start, end, horizons, origin_step, cov, fit_end)
        fc = fc[~imputed.reindex(fc["target"]).to_numpy()]
        fc.insert(0, "model", model.name)
        all_forecasts.append(fc)
    forecasts = pd.concat(all_forecasts, ignore_index=True)
    results = score(forecasts, scale)
    results.insert(2, "origin_step", origin_step)
    return results, forecasts


FORECAST_FILE_COLUMNS = [
    "model", "period_start", "period_end", "origin_step",
    "origin", "target", "horizon", "forecast", "q10", "q90", "actual",
]


def forecast_file(
    model: str, start: pd.Timestamp, end: pd.Timestamp, origin_step: int, directory: Path | None = None
) -> Path:
    """Path of the saved forecasts of one model, evaluation period and origin step."""
    directory = config.FORECASTS_DIR if directory is None else Path(directory)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")
    return directory / f"{start:%Y%m%d}-{end:%Y%m%d}_step{origin_step}_{slug}.parquet"


def save_forecasts(
    forecasts: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    origin_step: int,
    directory: Path | None = None,
) -> list[Path]:
    """Write the scored forecasts of a backtest (second output of `backtest`), one
    parquet file per model, for the dashboard. Columns: FORECAST_FILE_COLUMNS.
    An existing file of the same model, period and origin step is replaced."""
    paths = []
    for name, part in forecasts.groupby("model", sort=False):
        path = forecast_file(name, start, end, origin_step, directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = part.assign(period_start=start, period_end=end, origin_step=origin_step)
        out[FORECAST_FILE_COLUMNS].to_parquet(path, index=False)
        paths.append(path)
    return paths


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

    Rows are compared within one evaluation period and origin step (period_start,
    period_end, origin_step, where present). A period without the reference model is marked "not checked".
    """
    out = results.reset_index(drop=True)  # unique labels, e.g. after pd.concat
    out["flag"] = ""
    keys = [c for c in ("period_start", "period_end", "origin_step") if c in out.columns]
    parts = [part for _, part in out.groupby(keys, sort=False)] if keys else [out]
    for part in parts:
        idx = part.index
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
        columns={"n_origins": "origins", "origin_step": "origin step (h)", "rmse": "RMSE (°C)", "mae": "MAE (°C)",
                 "mase": "MASE", "coverage": "q10-q90 coverage"}
    )
    return "\n".join(
        [
            "# Backtest results",
            "",
            f"Evaluation period {start} to {end}. Rolling origin every `origin step` hours; each model "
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


RESULT_KEYS = ["model", "horizon", "period_start", "period_end", "origin_step"]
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
    if "origin_step" not in new.columns:
        new = new.assign(origin_step=1)
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False, na_values=[""])
        if "origin_step" not in old.columns:  # files from before origin steps existed
            old["origin_step"] = 1
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=RESULT_KEYS, keep="last")
    else:
        merged = new
    merged = flag_leakage(merged.drop(columns="flag", errors="ignore"), warn=False)
    merged = merged.reindex(columns=RESULT_COLUMNS).reset_index(drop=True)
    for col in ("horizon", "origin_step", "n_origins"):  # stay integers even after merging older layouts
        merged[col] = merged[col].astype("Int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return merged


def future_perturbation_audit(
    make_models,
    hourly: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cut: pd.Timestamp,
    origin_step: int = 1,
    shift: float = 25.0,
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Leakage audit: forecasts made at origins <= `cut` must not change when every
    value after `cut` is altered.

    `make_models(data)` builds fresh models from the data they would normally get
    (so data handed over at construction, e.g. early-stopping frames, is altered
    too). All numeric columns except the imputed flag are shifted by `shift` after
    `cut`. Returns, per model, the number of compared forecasts, the largest
    absolute change and whether the model passed.
    """
    if not start <= cut < end:
        raise ValueError("cut must lie inside the evaluation period.")
    altered = hourly.copy()
    cols = [c for c in altered.select_dtypes("number").columns if c != IMPUTED_COLUMN]
    altered.loc[altered.index > cut, cols] += shift

    _, a = backtest(make_models(hourly), hourly, start, end, origin_step=origin_step)
    _, b = backtest(make_models(altered), altered, start, end, origin_step=origin_step)
    keys = ["model", "origin", "horizon"]
    both = a[keys + ["forecast"]].merge(b[keys + ["forecast"]], on=keys, suffixes=("", "_altered"))
    both = both[both["origin"] <= cut]
    both["change"] = (both["forecast"] - both["forecast_altered"]).abs()
    out = (
        both.groupby("model", sort=False)
        .agg(n_compared=("change", "size"), max_change=("change", "max"))
        .reset_index()
    )
    out["passed"] = out["max_change"] <= tolerance
    return out
