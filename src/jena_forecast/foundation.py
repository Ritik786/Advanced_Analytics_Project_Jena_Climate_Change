"""Foundation models (spec: openspec/specs/foundation-models/spec.md).

Also SAP RPT-1-OSS (RPT1Direct) and the LightGBM benchmark of that spec.

Chronos-2 (`amazon/chronos-2`, via `Chronos2Pipeline` from chronos-forecasting),
zero-shot: nothing is learned from the training data; at each origin the model
gets the last `context_length` hours up to and including the origin. With
covariates it also gets humidity, pressure and wind speed over the same hours,
as past-only covariates (no values after the origin).

The point forecast is the 0.5 quantile; q10 and q90 are the 0.1 and 0.9
quantiles (config.QUANTILES). If the model ever returns crossing quantiles they
are sorted per hour (monotone rearrangement), so q10 <= median <= q90 always.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.features import (
    TARGET_COLUMN as FEATURE_TARGET,
    TARGET_TIME_COLUMN,
    feature_columns,
    feature_table,
    history_hours_needed,
    origin_features,
)
from jena_forecast.models import Forecast, Forecaster

log = logging.getLogger(__name__)

_PIPELINES: dict[tuple[str, str], object] = {}  # loaded once, shared by all instances


def select_device() -> str:
    """'cuda' when a GPU is available, else 'cpu'; logs which one is used."""
    import torch

    if torch.cuda.is_available():
        log.info("Chronos-2 runs on GPU (%s).", torch.cuda.get_device_name(0))
        return "cuda"
    log.warning("No GPU available: Chronos-2 runs on CPU.")
    return "cpu"


def load_pipeline(model_id: str = config.CHRONOS_MODEL_ID, device: str | None = None):
    """Load (or reuse) the Chronos-2 pipeline."""
    device = device or select_device()
    key = (model_id, device)
    if key not in _PIPELINES:
        from chronos import Chronos2Pipeline

        _PIPELINES[key] = Chronos2Pipeline.from_pretrained(model_id, device_map=device)
    return _PIPELINES[key]


def quantile_levels() -> list[float]:
    lo, hi = config.QUANTILES
    return [lo, 0.5, hi]


class Chronos2(Forecaster):
    """Chronos-2 zero-shot, univariate or with past covariates."""

    def __init__(
        self,
        context_length: int,
        use_covariates: bool = False,
        pipeline=None,
        covariates: tuple[str, ...] = config.CHRONOS_COVARIATES,
    ):
        if context_length < 1:
            raise ValueError("context_length must be positive.")
        self.context_length = context_length
        self.use_covariates = use_covariates
        self.covariates = tuple(covariates) if use_covariates else ()
        self.name = f"Chronos2{'+cov' if use_covariates else ''}(ctx={context_length})"
        self._pipeline = pipeline

    def fit(self, y_train: pd.Series, past_covariates: pd.DataFrame | None = None) -> "Chronos2":
        """Zero-shot: only loads the model and sets the seed; y_train is not used."""
        if self._pipeline is None:
            self._pipeline = load_pipeline()
        torch = sys.modules.get("torch")  # loaded with any real pipeline; fakes don't need it
        if torch is not None:
            torch.manual_seed(config.SEED)
        return self

    def context(self, history: pd.Series, past_covariates: pd.DataFrame | None = None) -> dict:
        """The model input at the origin history.index[-1]: the last context_length hours."""
        if history.isna().any():
            raise ValueError("History must not contain missing values.")
        target = history.iloc[-self.context_length :]
        inp = {"target": target.to_numpy(dtype=np.float32)}
        if self.covariates:
            if past_covariates is None:
                raise ValueError(f"{self.name} needs past_covariates.")
            if not past_covariates.index.equals(history.index):
                raise ValueError("past_covariates must cover exactly the history hours.")
            cov = past_covariates.loc[target.index, list(self.covariates)]
            if cov.isna().any().any():
                raise ValueError("Covariates must not contain missing values.")
            inp["past_covariates"] = {c: cov[c].to_numpy(dtype=np.float32) for c in self.covariates}
        return inp

    def predict(
        self, history: pd.Series, horizon: int, past_covariates: pd.DataFrame | None = None
    ) -> Forecast:
        if self._pipeline is None:
            raise RuntimeError(f"{self.name} must be fitted first.")
        inp = self.context(history, past_covariates)
        quantiles, _ = self._pipeline.predict_quantiles(
            [inp], prediction_length=horizon, quantile_levels=quantile_levels()
        )
        q = np.asarray(quantiles[0], dtype=float)  # (n_targets=1, horizon, 3)
        q = np.sort(q.reshape(horizon, 3), axis=1)
        return Forecast(q[:, 1], q10=q[:, 0], q90=q[:, 2])


def chronos_grid(pipeline=None) -> list[Chronos2]:
    """All tuning candidates: univariate and with covariates, each context length."""
    return [
        Chronos2(ctx, use_covariates=cov, pipeline=pipeline)
        for cov in (False, True)
        for ctx in config.CHRONOS_CONTEXT_LENGTHS
    ]


def choose_context(results: pd.DataFrame, horizon: int = config.CHRONOS_SELECTION_HORIZON):
    """Best context length per variant (univariate / +cov) and overall, by RMSE at `horizon`.

    `results` must only hold validation-period rows (the caller's backtest refuses 2016).
    Ties go to the shorter context. Returns (per-variant table, overall best model name).
    """
    rows = results[results["model"].str.startswith("Chronos2") & (results["horizon"] == horizon)]
    if rows.empty:
        raise ValueError(f"No Chronos-2 results at horizon {horizon}.")
    rows = rows.assign(
        variant=np.where(rows["model"].str.contains(r"\+cov"), "with covariates", "univariate"),
        context_length=rows["model"].str.extract(r"ctx=(\d+)")[0].astype(int),
    )
    rows = rows.sort_values(["rmse", "context_length"])  # ties go to the shorter context
    best = rows.groupby("variant", sort=True).head(1).sort_values("variant")
    table = best[["variant", "model", "context_length", "rmse", "mae"]].reset_index(drop=True)
    overall = rows["model"].iloc[0]
    return table, overall


# --- Tabular models (LightGBM, RPT-1) ----------------------------------------
HOUR = pd.Timedelta(hours=1)


def target_frame(model: Forecaster, y: pd.Series, covariates: pd.DataFrame | None) -> pd.DataFrame:
    """Target plus the model's covariates as one hourly frame (for the feature tables)."""
    if covariates is None:
        raise ValueError(f"{model.name} needs past_covariates.")
    if not covariates.index.equals(y.index):
        raise ValueError("past_covariates must cover exactly the same hours as the target.")
    return pd.concat([y.rename(config.TARGET_COLUMN), covariates[list(model.covariates)]], axis=1)


class LightGBMDirect(Forecaster):
    """One LightGBM regressor per horizon on the feature-engineering tables (direct
    forecasting), with early stopping and a fixed seed.

    The model declares the feature covariates (humidity, pressure, wind) and the
    `imputed` flag as covariates, so the backtest hands them over up to the
    training end (fit) or the origin (predict). The flag is only used to drop
    imputed targets from the training table; it is not a feature.

    `early_stopping_data` is the hourly frame of the early-stopping period. Two cases:

    - held out (2015 runs, `config.LGBM_STOPPING_FOR_VAL`): the frame is the end of
      the training period. Trees are fitted on targets before it and early-stopped on
      targets inside it; the model is then refit on all training targets with that
      number of trees. Only the frame's index is used; values come from the training data.
    - after training (final 2016 run, `config.LGBM_STOPPING_FOR_TEST`): the frame
      starts right after the training data and the early-stopped model is kept.

    It must never reach the test year. The point forecast is the regressor's prediction; there are no quantiles. Hours
    other than `horizons` are NaN (not forecast).
    """

    name = "LightGBM"

    def __init__(
        self,
        early_stopping_data: pd.DataFrame,
        horizons=config.HORIZONS,
        params: dict | None = None,
    ):
        if early_stopping_data.index.max() >= config.TEST_START:
            raise ValueError("Early-stopping data must not reach the test period.")
        self.covariates = (*config.FEATURE_COVARIATES.values(), IMPUTED_COLUMN)
        self.early_stopping_data = early_stopping_data
        self.horizons = tuple(horizons)
        self.params = dict(config.LGBM_PARAMS if params is None else params)
        self.models: dict[int, object] = {}
        self.feature_names_: dict[int, list[str]] = {}
        self.best_iteration_: dict[int, int] = {}

    def _frame(self, y: pd.Series, covariates: pd.DataFrame | None) -> pd.DataFrame:
        return target_frame(self, y, covariates)

    def fit(self, y_train: pd.Series, past_covariates: pd.DataFrame | None = None) -> "LightGBMDirect":
        import lightgbm as lgb

        train = self._frame(y_train, past_covariates)
        stop_start, stop_end = self.early_stopping_data.index.min(), self.early_stopping_data.index.max()
        self.held_out_ = bool(stop_end == train.index.max())
        if self.held_out_:
            if stop_start <= train.index.min():
                raise ValueError("A held-out early-stopping window must leave training data before it.")
            both = train
        elif stop_start == train.index.max() + HOUR:
            stop = self.early_stopping_data[[config.TARGET_COLUMN, *self.covariates]]
            both = pd.concat([train, stop])
        else:
            raise ValueError(
                "Early-stopping data must start right after the training data "
                "or be the end of the training period."
            )

        def regressor(**overrides):
            return lgb.LGBMRegressor(
                **{**self.params, **overrides},
                random_state=config.SEED,
                deterministic=True,
                force_row_wise=True,
                verbose=-1,
            )

        for h in self.horizons:
            train_table = feature_table(train, h)  # targets inside the training period only
            fit_table = (
                train_table[train_table[TARGET_TIME_COLUMN] < stop_start] if self.held_out_ else train_table
            )
            val_table = feature_table(both, h)
            val_table = val_table[val_table[TARGET_TIME_COLUMN] >= stop_start]
            cols = feature_columns(train_table)
            model = regressor()
            model.fit(
                fit_table[cols], fit_table[FEATURE_TARGET],
                eval_X=val_table[cols],
                eval_y=val_table[FEATURE_TARGET],
                callbacks=[lgb.early_stopping(config.LGBM_EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            best = int(model.best_iteration_)
            if self.held_out_:  # refit on all training targets with the chosen number of trees
                model = regressor(n_estimators=best)
                model.fit(train_table[cols], train_table[FEATURE_TARGET])
            self.models[h] = model
            self.feature_names_[h] = cols
            self.best_iteration_[h] = best
        return self

    def predict(
        self, history: pd.Series, horizon: int, past_covariates: pd.DataFrame | None = None
    ) -> Forecast:
        if not self.models:
            raise RuntimeError(f"{self.name} must be fitted first.")
        if len(history) < history_hours_needed():
            raise ValueError(f"{self.name} needs {history_hours_needed()} hours of history.")
        frame = self._frame(history, past_covariates)
        median = np.full(horizon, np.nan)
        for h in self.horizons:
            if h > horizon:
                continue
            x = origin_features(frame, h)[self.feature_names_[h]]
            if x.isna().any(axis=None):
                raise ValueError("Missing feature values at the origin.")
            # booster on a numpy row (columns already in training order): same trees as
            # LGBMRegressor.predict, without its per-call pandas checks
            booster = self.models[h].booster_
            median[h - 1] = float(booster.predict(x.to_numpy(), num_iteration=self.best_iteration_[h])[0])
        return Forecast(median)


# --- SAP RPT-1-OSS -----------------------------------------------------------
def load_rpt_regressor(context_size: int = config.RPT_CONTEXT_SIZE):
    """SAP_RPT_OSS_Regressor; downloads the gated checkpoint from Hugging Face
    (needs a logged-in token with access to SAP/sap-rpt-1-oss)."""
    select_device()  # the regressor picks the GPU itself; this logs which one is used
    from sap_rpt_oss import SAP_RPT_OSS_Regressor

    return SAP_RPT_OSS_Regressor(max_context_size=context_size, bagging=1)


def predict_rows(regressor, X: pd.DataFrame, chunk: int = config.RPT_PREDICT_CHUNK) -> np.ndarray:
    """Predict every row of X, `chunk` rows per call, never calling predict on one row.

    sap_rpt_oss squeezes a one-row prediction to a scalar and then fails to
    concatenate it ("zero-dimensional arrays cannot be concatenated"). A one-row
    chunk is therefore padded with a copy of that row and only the first prediction
    is kept. Rows are predicted independently, so the result equals row-by-row
    prediction.
    """
    if chunk < 2:
        raise ValueError("chunk must be at least 2 rows.")
    out = []
    for i in range(0, len(X), chunk):
        part = X.iloc[i : i + chunk]
        n = len(part)
        if n == 1:
            part = pd.concat([part, part])
        out.append(np.asarray(regressor.predict(part), dtype=float).reshape(-1)[:n])
    return np.concatenate(out) if out else np.empty(0)


class RPT1Direct(Forecaster):
    """SAP RPT-1-OSS as a direct forecaster, one prediction per horizon.

    In-context learning: at each origin t and horizon h, the context is the
    `context_size` most recent rows of the feature table for h whose target time is
    at or before t (built from the history up to t only; imputed targets dropped),
    and the query is the feature row of t. Features are the same columns as
    LightGBM (features.feature_columns). Point forecasts only; hours other than
    `horizons` are NaN.
    """

    name = "RPT-1"

    def __init__(
        self,
        context_size: int = config.RPT_CONTEXT_SIZE,
        horizons=config.HORIZONS,
        regressor=None,
    ):
        if context_size < 1:
            raise ValueError("context_size must be positive.")
        self.context_size = context_size
        self.horizons = tuple(horizons)
        self.covariates = (*config.FEATURE_COVARIATES.values(), IMPUTED_COLUMN)
        self._regressor = regressor
        self.feature_names_: dict[int, list[str]] = {}

    def fit(self, y_train: pd.Series, past_covariates: pd.DataFrame | None = None) -> "RPT1Direct":
        """No training: loads the model, sets the seed and records the feature columns."""
        if self._regressor is None:
            self._regressor = load_rpt_regressor(self.context_size)
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.manual_seed(config.SEED)
        frame = target_frame(self, y_train, past_covariates)
        for h in self.horizons:
            sample = frame.iloc[-(history_hours_needed() + h + 48):]
            self.feature_names_[h] = feature_columns(feature_table(sample, h))
        return self

    def context_table(self, frame: pd.DataFrame, h: int) -> pd.DataFrame:
        """The in-context rows at origin frame.index[-1]: target time <= origin."""
        # enough recent hours for context_size rows, plus warm-up, the horizon and slack
        # for rows dropped because their target was imputed
        hours = self.context_size + history_hours_needed() + h + self.context_size // 2
        table = feature_table(frame.iloc[-hours:], h)  # targets must lie inside `frame`
        return table.iloc[-self.context_size:]

    def predict(
        self, history: pd.Series, horizon: int, past_covariates: pd.DataFrame | None = None
    ) -> Forecast:
        if not self.feature_names_:
            raise RuntimeError(f"{self.name} must be fitted first.")
        frame = target_frame(self, history, past_covariates)
        median = np.full(horizon, np.nan)
        for h in self.horizons:
            if h > horizon:
                continue
            cols = self.feature_names_[h]
            context = self.context_table(frame, h)
            if context.empty:
                raise ValueError("No context rows before the origin.")
            query = origin_features(frame, h)[cols]
            if query.isna().any(axis=None):
                raise ValueError("Missing feature values at the origin.")
            self._regressor.fit(context[cols], context[FEATURE_TARGET])
            median[h - 1] = predict_rows(self._regressor, query)[0]  # padded: never one row
        return Forecast(median)
