"""Common forecaster interface and baseline models (see openspec/specs/evaluation)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from jena_forecast import config


class Forecaster(ABC):
    """Interface every model implements.

    fit(y_train)               -- called once with the hourly training target.
    predict(history, horizon)  -- history is the hourly target up to and including
                                  the forecast origin; returns `horizon` values for
                                  origin + 1 h ... origin + horizon h.
    """

    name: str = "Forecaster"

    @abstractmethod
    def fit(self, y_train: pd.Series) -> "Forecaster":
        ...

    @abstractmethod
    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        ...


class SeasonalNaive(Forecaster):
    """Forecast origin + h with the last observed value one or more seasons earlier."""

    def __init__(self, season_length: int = config.SEASON_LENGTH):
        self.season_length = season_length
        self.name = f"SeasonalNaive(m={season_length})"

    def fit(self, y_train: pd.Series) -> "SeasonalNaive":
        return self  # nothing to learn

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        m = self.season_length
        if len(history) < m:
            raise ValueError(f"SeasonalNaive needs at least {m} hours of history.")
        last_season = history.to_numpy()[-m:]  # y[t-m+1] ... y[t]
        # y[t + h - m*ceil(h/m)] is last_season[(h - 1) % m]
        return np.array([last_season[(h - 1) % m] for h in range(1, horizon + 1)], dtype=float)

    @staticmethod
    def source_lag(h: int, season_length: int = config.SEASON_LENGTH) -> int:
        """How many hours before the origin the forecast for origin + h is taken from."""
        return season_length * math.ceil(h / season_length) - h
