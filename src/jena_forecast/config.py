"""Central project settings. Import from here; do not hard-code these values elsewhere."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# --- Data source -------------------------------------------------------------
DATA_URL: str = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    "jena_climate_2009_2016.csv.zip"
)
RAW_ZIP_PATH: Path = RAW_DATA_DIR / "jena_climate_2009_2016.csv.zip"
RAW_CSV_PATH: Path = RAW_DATA_DIR / "jena_climate_2009_2016.csv"
HOURLY_DATA_PATH: Path = PROCESSED_DATA_DIR / "jena_hourly.parquet"

DATETIME_COLUMN: str = "Date Time"
DATETIME_FORMAT: str = "%d.%m.%Y %H:%M:%S"
TARGET_COLUMN: str = "T (degC)"
FREQUENCY: str = "h"  # raw data is 10-minute; we forecast hourly

# --- Splits (inclusive, hourly timestamps) -----------------------------------
# Train: 2009-2014 | Tune/validation: 2015 | Test: 2016 (final evaluation only).
TRAIN_START: pd.Timestamp = pd.Timestamp("2009-01-01 00:00:00")
TRAIN_END: pd.Timestamp = pd.Timestamp("2014-12-31 23:00:00")
VAL_START: pd.Timestamp = pd.Timestamp("2015-01-01 00:00:00")
VAL_END: pd.Timestamp = pd.Timestamp("2015-12-31 23:00:00")
TEST_START: pd.Timestamp = pd.Timestamp("2016-01-01 00:00:00")
TEST_END: pd.Timestamp = pd.Timestamp("2016-12-31 23:00:00")

# --- Forecasting setup -------------------------------------------------------
HORIZONS: tuple[int, ...] = (1, 24, 168)  # hours ahead
SEASON_LENGTH: int = 24  # daily seasonality in hourly data

# --- Reproducibility ---------------------------------------------------------
SEED: int = 42
