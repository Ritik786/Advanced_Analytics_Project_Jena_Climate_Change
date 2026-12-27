# evaluation Specification

## Purpose
Define the common forecaster interface and the rolling-origin backtest used to compare models on
hourly temperature `T (degC)` without data leakage. All dates, horizons and the season length come
from `src/jena_forecast/config.py`.

## Requirements

### Requirement: Common forecaster interface
Every model SHALL implement `Forecaster` with `fit(y_train)` and `predict(history, horizon)`.
`fit` receives the hourly training target only. `predict` receives the hourly target up to and
including the forecast origin and SHALL return a `Forecast` for origin + 1 h … origin + horizon h:
a `median` (the point forecast) and optional `q10` and `q90` (`config.QUANTILES`), both or neither.

#### Scenario: Forecast length matches horizon
- **WHEN** `predict(history, horizon=H)` is called
- **THEN** it returns a `Forecast` whose median has exactly H finite values, one per hour after the origin

#### Scenario: Quantiles are ordered
- **WHEN** a `Forecast` has `q10` and `q90`
- **THEN** they have the same length as the median and q10 ≤ median ≤ q90 for every hour; otherwise it is refused

#### Scenario: Past covariates
- **WHEN** a model lists data columns in `covariates`
- **THEN** `fit` and `predict` also receive `past_covariates`: those columns over exactly the training / history hours, never later; other models do not receive them

#### Scenario: Direct model with a few horizons
- **WHEN** a model forecasts only some hours (e.g. one direct model per horizon in `HORIZONS`)
- **THEN** the other hours of its median are NaN, and the backtest refuses a NaN at a horizon it scores

#### Scenario: Point-only model
- **WHEN** a model provides no quantiles (e.g. naive, seasonal naive)
- **THEN** `q10` and `q90` are empty and its interval coverage is reported as missing

### Requirement: Seasonal naive baseline
`SeasonalNaive` SHALL forecast origin + h with the last observed value at the same position in the
season: `y[origin + h - m * ceil(h / m)]`, with `m = SEASON_LENGTH` (24).

#### Scenario: Forecast repeats the last observed day
- **WHEN** history ends at origin t and horizon is 1, 24 or 168
- **THEN** the forecast for t + h equals y at t + h − 24·ceil(h / 24) (t − 23 for h = 1; t for h = 24 and h = 168)

#### Scenario: History shorter than one season
- **WHEN** history has fewer than `SEASON_LENGTH` values
- **THEN** `predict` raises an error

### Requirement: Rolling-origin backtest without leakage
The backtest SHALL fit each model once on the training period (for the test run, the smoothing
models refit on 2009-2015, `config.ES_FIT_END_FOR_TEST`; a fit never reaches the evaluation period),
then issue a forecast at every origin, passing only the target up to and including that origin. For every horizon in `HORIZONS` the
scored targets SHALL be exactly the hours of the evaluation period, so origins start `max(HORIZONS)`
hours before the period begins.

#### Scenario: Models never see the future
- **WHEN** a forecast is made at origin t
- **THEN** the history passed to the model ends at t and every scored target lies after t

#### Scenario: Same target hours at every horizon
- **WHEN** the validation period is backtested
- **THEN** each horizon scores the same set of target hours, all inside the period

### Requirement: Origin step for tuning runs
The backtest SHALL take an `origin_step` (default 1 hour). Expensive tuning runs MAY use a coarser
step (`config.TUNING_ORIGIN_STEP`, 168 h), and the final 2016 run uses `config.FINAL_ORIGIN_STEP`
(24 h, origins at 00:00, the same for every model); each horizon then scores the period hours its
origins reach. The step SHALL be stored with the results, and results with different steps SHALL NOT be
compared with each other.

#### Scenario: Coarse origin step
- **WHEN** the backtest runs with `origin_step` = 168
- **THEN** origins are 168 hours apart, every scored target lies in the period, and the results carry origin_step 168

### Requirement: Test year is protected
The backtest SHALL refuse any evaluation period that overlaps the test period unless the caller
explicitly sets `allow_test=True` (final evaluation only). Data after the evaluation period SHALL NOT
be passed to the backtest.

#### Scenario: Tuning run touches 2016
- **WHEN** a backtest is requested for a period overlapping the test period without `allow_test=True`
- **THEN** it raises an error before any model is fitted

### Requirement: Scoring
Results SHALL report, per model and horizon: RMSE and MAE in °C of the median, MASE, coverage
(the share of scored targets with q10 ≤ actual ≤ q90; missing for point-only models) and
`n_origins` (the number of scored forecast origins). Target hours whose temperature was imputed
SHALL be excluded from scoring.

#### Scenario: Metrics by hand
- **WHEN** errors and intervals are known for a few forecasts
- **THEN** RMSE, MAE, MASE, coverage and n_origins equal the values computed by hand

#### Scenario: Imputed targets are not scored
- **WHEN** a target hour is flagged `imputed`
- **THEN** it is left out of every metric and of `n_origins`

### Requirement: MASE scale
MASE SHALL divide the MAE by the in-sample MAE of the one-step seasonal naive forecast,
|y_t − y_{t−24}|, over the training period only. Pairs with an imputed hour SHALL be left out.

#### Scenario: MASE scale uses training data only
- **WHEN** the MASE scale is computed
- **THEN** it uses only hours up to the end of the training period, and changing later values does not change it

### Requirement: Shared results file
Every backtest run SHALL add its results to `reports/results.csv` (`config.RESULTS_CSV`) with the
columns model, horizon, period_start, period_end, origin_step, n_origins, rmse, mae, mase,
coverage, flag and run_date. A re-run of the same model, horizon, period and origin step SHALL
replace its earlier row rather than add a duplicate. The `flag` column holds the leakage check of the testing-and-quality
spec, recomputed for the whole file.

#### Scenario: Re-running a backtest
- **WHEN** the same model is backtested again on the same period
- **THEN** results.csv has one row per model, horizon, period and origin step, holding the latest result

#### Scenario: Older file layout
- **WHEN** results.csv was written with other columns
- **THEN** it is rewritten with exactly the columns above

### Requirement: Saved forecasts
The backtest scripts SHALL save the scored forecasts of each model, period and origin step as one
parquet file in `reports/forecasts/` (`config.FORECASTS_DIR`) with the columns model, period_start,
period_end, origin_step, origin, target, horizon, forecast, q10, q90 and actual, for the dashboard.
A re-run SHALL replace the file of the same model, period and origin step.

#### Scenario: Forecast file per model
- **WHEN** a backtest script runs
- **THEN** each of its models has one forecast file, whose rows are the forecasts that were scored

### Requirement: Final evaluation report
After the final 2016 run, `scripts/final_report.py` SHALL build, from saved results and forecasts
only, `reports/results_final.csv` (all models, leakage rule applied), the figures
`results_by_horizon.png` and `example_week.png`, and Diebold-Mariano tests of the Chronos-2 model
chosen on 2015 against `config.DM_VERSUS` at `config.DM_HORIZONS`. No setting SHALL change after
2016 results have been seen.

#### Scenario: Overlapping forecast windows
- **WHEN** the horizon is longer than the origin step
- **THEN** the Diebold-Mariano variance uses autocovariances up to ceil(h / step) - 1 lags

#### Scenario: RPT-1 added later
- **WHEN** the Colab 2016 RPT-1 results are put into `reports/`
- **THEN** re-running the report adds RPT-1 without running any other model
