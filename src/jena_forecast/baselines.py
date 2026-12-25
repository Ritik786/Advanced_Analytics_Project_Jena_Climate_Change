"""Baseline models from class (spec: openspec/specs/baseline-models/spec.md).

Naive, seasonal naive, and single / double (Holt, damped) / triple (additive
Holt-Winters) exponential smoothing. All implement the common `Forecaster`
interface from the evaluation spec.

Exponential smoothing: parameters (alpha, beta, gamma, phi and the initial
states) are estimated once by maximum likelihood with statsmodels' ETSModel on
the training data. In the backtest the parameters stay fixed; at each origin the
model only runs the ETS state update over the observations it has not seen yet
(error-correction form, additive errors):

    yhat_t = l + phi*b + s_{t-m}          e_t = y_t - yhat_t
    l     <- l + phi*b + alpha*e_t        b   <- phi*b + beta*e_t
    s_t    = s_{t-m} + gamma*e_t

This reproduces statsmodels' fitted values exactly (tested), and the state at an
origin depends only on data up to that origin.

Prediction intervals (q10, q90) are analytic: for these additive-error models the
h-step forecast error is normal with variance

    var_h = sigma2 * (1 + sum_{j=1}^{h-1} c_j^2),  c_j = alpha + beta*phi_j + gamma*[j % m == 0]

where phi_j = phi + ... + phi^j (damped), j (undamped trend) or 0 (no trend), and
sigma2 is the mean squared one-step training residual (Hyndman et al. 2008,
class 1). This is the same formula statsmodels uses (tested against it). Naive and
seasonal naive are point-only models.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from jena_forecast import config
from jena_forecast.models import Forecast, Forecaster


# --- Naive models ------------------------------------------------------------
class Naive(Forecaster):
    """Repeat the last observed value."""

    name = "Naive"

    def fit(self, y_train: pd.Series) -> "Naive":
        return self

    def predict(self, history: pd.Series, horizon: int) -> Forecast:
        if len(history) == 0:
            raise ValueError("Naive needs at least one observation.")
        return Forecast(np.full(horizon, float(history.iloc[-1])))


class SeasonalNaive(Forecaster):
    """Forecast origin + h with the last observed value one or more seasons earlier."""

    def __init__(self, season_length: int = config.SEASON_LENGTH):
        self.season_length = season_length
        self.name = f"SeasonalNaive(m={season_length})"

    def fit(self, y_train: pd.Series) -> "SeasonalNaive":
        return self  # nothing to learn

    def predict(self, history: pd.Series, horizon: int) -> Forecast:
        m = self.season_length
        if len(history) < m:
            raise ValueError(f"SeasonalNaive needs at least {m} hours of history.")
        last_season = history.to_numpy()[-m:]  # y[t-m+1] ... y[t]
        # y[t + h - m*ceil(h/m)] is last_season[(h - 1) % m]
        return Forecast(last_season[(np.arange(1, horizon + 1) - 1) % m].astype(float))

    @staticmethod
    def source_lag(h: int, season_length: int = config.SEASON_LENGTH) -> int:
        """How many hours before the origin the forecast for origin + h is taken from."""
        return season_length * math.ceil(h / season_length) - h


# --- Exponential smoothing ---------------------------------------------------
class _ExpSmoothing(Forecaster):
    """Shared ETS(A, trend, season) logic: MLE fit once, then state updates only."""

    trend: str | None = None
    damped: bool = False
    seasonal: str | None = None

    def __init__(self, season_length: int = config.SEASON_LENGTH):
        self.m = season_length if self.seasonal else 1
        self.params: dict[str, float] = {}
        self._start: pd.Timestamp | None = None
        self._reset_cache()

    # parameters ------------------------------------------------------------
    @property
    def alpha(self) -> float:
        return self.params["alpha"]

    @property
    def beta(self) -> float | None:
        return self.params.get("beta")

    @property
    def gamma(self) -> float | None:
        return self.params.get("gamma")

    @property
    def phi(self) -> float:
        return self.params.get("phi", 1.0)

    def fit(self, y_train: pd.Series) -> "_ExpSmoothing":
        if y_train.isna().any():
            raise ValueError("Exponential smoothing needs a training series without gaps.")
        model = ETSModel(
            pd.Series(y_train.to_numpy(dtype=float)),
            error="add",
            trend=self.trend,
            damped_trend=self.damped,
            seasonal=self.seasonal,
            seasonal_periods=self.m if self.seasonal else None,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # optimiser chatter; convergence is checked below
            res = model.fit(disp=False)
        if isinstance(res.mle_retvals, dict) and not res.mle_retvals.get("converged", True):
            raise RuntimeError(f"{self.name}: maximum-likelihood fit did not converge.")
        p = dict(zip(model.param_names, np.asarray(res.params, dtype=float)))
        self.params = {"alpha": p["smoothing_level"]}
        if self.trend:
            self.params["beta"] = p["smoothing_trend"]
        if self.damped:
            self.params["phi"] = p["damping_trend"]
        if self.seasonal:
            self.params["gamma"] = p["smoothing_seasonal"]
        self._init_level = p["initial_level"]
        self._init_trend = p.get("initial_trend", 0.0)
        self._init_season = (
            np.asarray(res.initial_seasonal, dtype=float) if self.seasonal else np.zeros(1)
        )
        self.fitted_values_ = np.asarray(res.fittedvalues, dtype=float)
        self.sigma2 = float(np.mean((y_train.to_numpy(dtype=float) - self.fitted_values_) ** 2))
        self._start = y_train.index[0]
        self._reset_cache()
        return self

    # state update ----------------------------------------------------------
    def _reset_cache(self) -> None:
        self._n_seen = 0
        self._last_seen: pd.Timestamp | None = None
        self._state: tuple[float, float, np.ndarray] | None = None

    def _initial_state(self) -> tuple[float, float, np.ndarray]:
        return self._init_level, self._init_trend, self._init_season.copy()

    def _update(self, state, values: np.ndarray, record: list | None = None):
        level, trend, season = state  # season[0] = s_{t-m+1} ... season[-1] = s_t
        a = self.alpha
        b = self.beta or 0.0
        g = self.gamma or 0.0
        phi = self.phi
        season = list(season)
        for y in values:
            yhat = level + phi * trend + season[0]
            if record is not None:
                record.append(yhat)
            e = y - yhat
            level = level + phi * trend + a * e
            trend = phi * trend + b * e
            season.append(season.pop(0) + g * e)
        return level, trend, np.asarray(season)

    def one_step_fitted(self, y: pd.Series) -> np.ndarray:
        """One-step-ahead fitted values over `y` from the initial state (for checking)."""
        out: list[float] = []
        self._update(self._initial_state(), y.to_numpy(dtype=float), out)
        return np.asarray(out)

    def forecast_variance(self, horizon: int) -> np.ndarray:
        """Variance of the 1 ... horizon step forecast errors (analytic, class 1 ETS)."""
        j = np.arange(1, horizon)  # j = 1 ... h-1
        if self.damped:
            phi_j = np.cumsum(self.phi ** j)
        elif self.trend:
            phi_j = j.astype(float)
        else:
            phi_j = np.zeros(len(j))
        c = self.alpha + (self.beta or 0.0) * phi_j
        if self.seasonal:
            c = c + (self.gamma or 0.0) * (j % self.m == 0)
        return self.sigma2 * (1.0 + np.concatenate([[0.0], np.cumsum(c**2)]))

    def predict(self, history: pd.Series, horizon: int) -> Forecast:
        if not self.params:
            raise RuntimeError(f"{self.name} must be fitted first.")
        if history.index[0] != self._start:
            raise ValueError("History must start where the training series started.")
        if history.isna().any():
            raise ValueError("History must not contain missing values.")
        n = len(history)
        continues = (
            self._state is not None
            and n >= self._n_seen
            and (self._n_seen == 0 or history.index[self._n_seen - 1] == self._last_seen)
        )
        if not continues:  # first call, going back in time, or a different history
            self._state, self._n_seen = self._initial_state(), 0
        new = history.to_numpy(dtype=float)[self._n_seen :]
        self._state = self._update(self._state, new)  # parameters stay fixed
        self._n_seen = n
        self._last_seen = history.index[-1]

        level, trend, season = self._state
        steps = np.arange(1, horizon + 1)
        if self.damped:
            damp = np.cumsum(self.phi ** steps)  # phi + phi^2 + ... + phi^h
        else:
            damp = steps.astype(float)
        fc = level + damp * trend if self.trend else np.full(horizon, level)
        if self.seasonal:
            fc = fc + season[(steps - 1) % self.m]
        sd = np.sqrt(self.forecast_variance(horizon))
        lo, hi = config.QUANTILES
        return Forecast(fc, q10=fc + norm.ppf(lo) * sd, q90=fc + norm.ppf(hi) * sd)


class SingleExpSmoothing(_ExpSmoothing):
    """Simple exponential smoothing, alpha by maximum likelihood (flat forecast)."""

    name = "SES"


class DoubleExpSmoothing(_ExpSmoothing):
    """Holt's linear trend method with a damped trend."""

    name = "Holt(damped)"
    trend = "add"
    damped = True


class TripleExpSmoothing(_ExpSmoothing):
    """Additive Holt-Winters with seasonal period config.SEASON_LENGTH."""

    trend = "add"
    seasonal = "add"

    def __init__(self, season_length: int = config.SEASON_LENGTH):
        super().__init__(season_length)
        self.name = f"HoltWinters(m={season_length})"


def all_baselines() -> list[Forecaster]:
    return [Naive(), SeasonalNaive(), SingleExpSmoothing(), DoubleExpSmoothing(), TripleExpSmoothing()]
