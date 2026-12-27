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
DATA_QUALITY_REPORT_PATH: Path = REPORTS_DIR / "data_quality.md"
EDA_SUMMARY_PATH: Path = REPORTS_DIR / "eda_summary.md"
EDA_COVARIATE_TABLE_PATH: Path = REPORTS_DIR / "eda_covariate_correlation.csv"
# EDA (exploratory-analysis spec) uses the training period only.
EDA_COVARIATES: tuple[str, ...] = ("rh (%)", "p (mbar)", "wv (m/s)")  # humidity, pressure, wind
EDA_EXAMPLE_WEEK_START: pd.Timestamp = pd.Timestamp("2014-07-07 00:00:00")  # a Monday

DATETIME_COLUMN: str = "Date Time"
DATETIME_FORMAT: str = "%d.%m.%Y %H:%M:%S"
TARGET_COLUMN: str = "T (degC)"
FREQUENCY: str = "h"  # raw data is 10-minute; we forecast hourly
RAW_FREQUENCY: str = "10min"
# EU daylight-saving switches: last Sunday of March / October, clock change at 02:00 local.
DST_SWITCH_MONTHS: tuple[int, int] = (3, 10)
DST_SWITCH_HOUR: int = 2

# --- Cleaning ----------------------------------------------------------------
# The raw file marks missing wind readings with -9999.
SENTINEL_VALUE: float = -9999.0
WIND_SPEED_COLUMN: str = "wv (m/s)"
MAX_WIND_SPEED_COLUMN: str = "max. wv (m/s)"
WIND_DIRECTION_COLUMN: str = "wd (deg)"
# Plausibility checks (data-preparation spec): after cleaning, any value outside these
# bounds stops the pipeline with an error.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "T (degC)": (-30.0, 40.0),
    "wv (m/s)": (0.0, float("inf")),
    "max. wv (m/s)": (0.0, float("inf")),
}
# Hourly gaps up to this length are filled by time-based linear interpolation; longer
# gaps are filled with the value one season earlier, flagged and listed in the report.
MAX_INTERPOLATION_GAP_HOURS: int = 6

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

# --- Features (feature-engineering spec) -------------------------------------
# Lag 0 = temperature at the origin t itself (known at t: the hour ending at t).
FEATURE_TARGET_LAGS: tuple[int, ...] = (0, *range(1, 25), 48, 168)  # hours
FEATURE_ROLLING_WINDOWS: tuple[int, ...] = (24, 168)  # hours, values strictly before t
FEATURE_COVARIATES: dict[str, str] = {  # short feature prefix -> data column
    "rh": "rh (%)",  # humidity
    "p": "p (mbar)",  # pressure
    "wv": "wv (m/s)",  # wind speed
}
FEATURE_COVARIATE_LAGS: tuple[int, ...] = (1, 24)  # hours; never lag 0
DAYS_PER_YEAR: float = 365.25

# --- Evaluation --------------------------------------------------------------
RESULTS_DIR: Path = REPORTS_DIR / "results"
RESULTS_CSV: Path = REPORTS_DIR / "results.csv"  # shared results file (all models, periods)
FORECASTS_DIR: Path = REPORTS_DIR / "forecasts"  # one parquet per model, period and origin step
VAL_BACKTEST_CSV: Path = RESULTS_DIR / "backtest_val.csv"
VAL_BACKTEST_REPORT: Path = REPORTS_DIR / "backtest_val.md"
TEST_BACKTEST_CSV: Path = RESULTS_DIR / "backtest_test.csv"  # final 2016 run (scripts/run_all.py)
TEST_BACKTEST_REPORT: Path = REPORTS_DIR / "backtest_test.md"
# Final 2016 run, fixed before it is run (no setting may change after seeing 2016 results):
FINAL_ORIGIN_STEP: int = 24  # one origin a day at 00:00, the same origins for every model
ES_FIT_END_FOR_TEST: pd.Timestamp = VAL_END  # smoothing parameters refit on 2009-2015 (baseline spec)
FINAL_EXAMPLE_ORIGIN: pd.Timestamp = pd.Timestamp("2016-07-04 00:00:00")  # example_week.png: 168 h after it
DM_VERSUS: tuple[str, ...] = ("HoltWinters(m=24)", "Naive")  # Chronos-2 is tested against these
DM_HORIZONS: tuple[int, ...] = (24, 168)
DM_LOSS: str = "squared"  # Diebold-Mariano loss, matching the RMSE used for selection
RESULTS_FINAL_CSV: Path = REPORTS_DIR / "results_final.csv"  # 2016 results of all models
FINAL_REPORT: Path = REPORTS_DIR / "final_report.md"
DM_TESTS_CSV: Path = RESULTS_DIR / "dm_tests.csv"
ES_PARAMS_TEST_CSV: Path = RESULTS_DIR / "es_params_test.csv"  # parameters fitted on 2009-2015
EXAMPLE_WEEK_PATHS: Path = RESULTS_DIR / "example_week_paths.parquet"
FIG_RESULTS_BY_HORIZON: Path = FIGURES_DIR / "results_by_horizon.png"
FIG_EXAMPLE_WEEK: Path = FIGURES_DIR / "example_week.png"
QUANTILES: tuple[float, float] = (0.1, 0.9)  # q10 and q90; nominal interval coverage 80 %
# Leakage check (testing-and-quality spec): flag a model whose MAE at any horizon is
# below this fraction of Naive's MAE at the same horizon.
LEAKAGE_MAE_RATIO: float = 0.5
LEAKAGE_REFERENCE_MODEL: str = "Naive"
# Hours between forecast origins in expensive tuning runs (the default backtest uses 1).
TUNING_ORIGIN_STEP: int = 168

# --- Foundation models (foundation-models spec) ------------------------------
CHRONOS_MODEL_ID: str = "amazon/chronos-2"
CHRONOS_CONTEXT_LENGTHS: tuple[int, ...] = (512, 2048, 8192)  # hours, tuned on 2015
CHRONOS_COVARIATES: tuple[str, ...] = tuple(FEATURE_COVARIATES.values())  # past-only
CHRONOS_SELECTION_HORIZON: int = 24  # context length chosen by RMSE at this horizon
# Final: chosen on 2015 by 24-hour RMSE (2.686 univariate, 2.713 with covariates; see
# reports/chronos_tuning_val.md). Overall best: univariate, 2048 hours.
CHRONOS_FINAL_CONTEXT: dict[str, int] = {"univariate": 2048, "with covariates": 2048}
CHRONOS_FINAL_PRIMARY: str = "univariate"  # overall best on 2015; the Diebold-Mariano tests use it
CHRONOS_TUNING_CSV: Path = RESULTS_DIR / "chronos_tuning_val.csv"
CHRONOS_TUNING_REPORT: Path = REPORTS_DIR / "chronos_tuning_val.md"
# Final, not tuned on 2015: the number of trees is chosen by early stopping at run time
# (Jul-Dec 2014 for 2015 runs, 2015 for the final 2016 run; see LGBM_STOPPING_FOR_*).
LGBM_PARAMS: dict = {  # LightGBM benchmark, one direct regressor per horizon
    "objective": "regression",  # squared error; early stopping on validation RMSE
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "n_estimators": 5000,  # upper bound; early stopping picks the number of trees
}
LGBM_EARLY_STOPPING_ROUNDS: int = 100
# Early-stopping window (inclusive). 2015 runs: the last half of the training period, held
# out to choose the number of trees, then the model is refit on all training data, so 2015
# plays no part. Final 2016 run: the tuning year 2015, right after the training data.
LGBM_STOPPING_FOR_VAL: tuple = (pd.Timestamp("2014-07-01 00:00:00"), TRAIN_END)
LGBM_STOPPING_FOR_TEST: tuple = (VAL_START, VAL_END)
LGBM_VAL_CSV: Path = RESULTS_DIR / "lightgbm_val.csv"
LGBM_VAL_REPORT: Path = REPORTS_DIR / "lightgbm_val.md"
REPO_URL: str = "https://github.com/Ritik786/Advanced_Analytics_Project_Jena_Climate_Change.git"
# Final: the only RPT-1 context size run on 2015 (not tuned against other sizes).
RPT_CONTEXT_SIZE: int = 2000  # most recent feature-table rows used as in-context examples
RPT_PREDICT_CHUNK: int = 256  # rows per predict call; a one-row chunk is padded (library bug)
RPT_RESULTS_CSV: Path = REPORTS_DIR / "results_rpt1.csv"  # written by the Colab run
RPT_VAL_REPORT: Path = REPORTS_DIR / "rpt1_val.md"
RPT_FINAL_RESULTS_CSV: Path = REPORTS_DIR / "results_rpt1_final.csv"  # 2016 Colab run
RPT_FINAL_REPORT: Path = REPORTS_DIR / "rpt1_final.md"
RPT_EXAMPLE_WEEK_PATHS: Path = RESULTS_DIR / "example_week_paths_rpt1.parquet"

# --- Reproducibility ---------------------------------------------------------
SEED: int = 42
DEFAULT_SUITE_SECONDS: int = 120  # `pytest` without options must finish faster (testing spec)
