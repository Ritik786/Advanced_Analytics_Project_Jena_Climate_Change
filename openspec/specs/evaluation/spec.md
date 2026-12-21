# evaluation Specification

## Purpose
Define the common forecaster interface and the rolling-origin backtest used to compare models on
hourly temperature `T (degC)` without data leakage. All dates, horizons and the season length come
from `src/jena_forecast/config.py`.

## Requirements

### Requirement: Common forecaster interface
Every model SHALL implement `Forecaster` with `fit(y_train)` and `predict(history, horizon)`.
`fit` receives the hourly training target only. `predict` receives the hourly target up to and
including the forecast origin and SHALL return `horizon` values for origin + 1 h … origin + horizon h.

#### Scenario: Forecast length matches horizon
- **WHEN** `predict(history, horizon=H)` is called
- **THEN** it returns exactly H finite values, one per hour after the origin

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
The backtest SHALL fit each model once on the training period, then issue a forecast at every hourly
origin, passing only the target up to and including that origin. For every horizon in `HORIZONS` the
scored targets SHALL be exactly the hours of the evaluation period, so origins start `max(HORIZONS)`
hours before the period begins.

#### Scenario: Models never see the future
- **WHEN** a forecast is made at origin t
- **THEN** the history passed to the model ends at t and every scored target lies after t

#### Scenario: Same target hours at every horizon
- **WHEN** the validation period is backtested
- **THEN** each horizon scores the same set of target hours, all inside the period

### Requirement: Test year is protected
The backtest SHALL refuse any evaluation period that overlaps the test period unless the caller
explicitly sets `allow_test=True` (final evaluation only). Data after the evaluation period SHALL NOT
be passed to the backtest.

#### Scenario: Tuning run touches 2016
- **WHEN** a backtest is requested for a period overlapping the test period without `allow_test=True`
- **THEN** it raises an error before any model is fitted

### Requirement: Scoring
Results SHALL report MAE in °C per model and horizon, together with the number of scored forecasts.
Target hours whose temperature was imputed SHALL be excluded from scoring.

#### Scenario: Imputed targets are not scored
- **WHEN** a target hour is flagged `imputed`
- **THEN** it is left out of the MAE and of the forecast count
