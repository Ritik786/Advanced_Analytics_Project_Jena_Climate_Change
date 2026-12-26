"""Foundation models (spec: openspec/specs/foundation-models/spec.md).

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

import numpy as np
import pandas as pd

from jena_forecast import config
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

    def fit(self, y_train: pd.Series) -> "Chronos2":
        """Zero-shot: only loads the model and sets the seed; y_train is not used."""
        import torch

        torch.manual_seed(config.SEED)
        if self._pipeline is None:
            self._pipeline = load_pipeline()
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

