"""Common forecaster interface (spec: openspec/specs/evaluation).

Models live in their own modules, e.g. jena_forecast.baselines.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Forecast:
    """Forecasts for origin + 1 h ... origin + horizon h.

    `median` is the point forecast. `q10` and `q90` are the 10 % and 90 % quantiles
    (config.QUANTILES); point-only models leave both as None. A direct model that
    forecasts only some horizons (e.g. LightGBM at 1, 24, 168 h) puts NaN at the
    other hours; the backtest refuses NaN at a horizon it scores.
    """

    median: np.ndarray
    q10: np.ndarray | None = None
    q90: np.ndarray | None = None

    def __post_init__(self) -> None:
        median = np.asarray(self.median, dtype=float)
        if median.ndim != 1 or np.isinf(median).any() or np.isnan(median).all():
            raise ValueError("median must be a 1-D array of finite values (NaN = not forecast).")
        object.__setattr__(self, "median", median)
        if (self.q10 is None) != (self.q90 is None):
            raise ValueError("Give both q10 and q90, or neither.")
        if self.q10 is None:
            return
        q10 = np.asarray(self.q10, dtype=float)
        q90 = np.asarray(self.q90, dtype=float)
        if q10.shape != median.shape or q90.shape != median.shape:
            raise ValueError("q10, median and q90 must have the same length.")
        given = ~np.isnan(median)
        if not (np.isfinite(q10[given]).all() and np.isfinite(q90[given]).all()):
            raise ValueError("q10 and q90 must be finite wherever the median is.")
        if (q10 > median).any() or (median > q90).any():
            raise ValueError("Quantiles must be ordered: q10 <= median <= q90.")
        object.__setattr__(self, "q10", q10)
        object.__setattr__(self, "q90", q90)

    @property
    def has_intervals(self) -> bool:
        return self.q10 is not None

    def __len__(self) -> int:
        return len(self.median)


class Forecaster(ABC):
    """Interface every model implements.

    fit(y_train)               -- called once with the hourly training target.
    predict(history, horizon)  -- history is the hourly target up to and including
                                  the forecast origin; returns a Forecast with
                                  `horizon` values for origin + 1 h ... origin + horizon h.

    A model that lists data columns in `covariates` is called as
    fit(y_train, past_covariates=...) and predict(history, horizon, past_covariates=...),
    where past_covariates holds those columns over the same hours as y_train /
    history (never later). Models with no covariates are called without it.
    """

    name: str = "Forecaster"
    covariates: tuple[str, ...] = ()

    @abstractmethod
    def fit(self, y_train: pd.Series) -> "Forecaster":
        ...

    @abstractmethod
    def predict(self, history: pd.Series, horizon: int) -> Forecast:
        ...
