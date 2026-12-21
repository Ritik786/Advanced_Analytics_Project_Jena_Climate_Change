# baseline-models Specification

Owner: Shivam · Reviewer: Ritik Advani

## Purpose
The methods from class, used as the benchmark: naive, seasonal naive, and single, double and
triple exponential smoothing. All implement the common interface from the evaluation spec.

## Requirements

### Requirement: Naive and seasonal naive
The system SHALL provide a naive model (repeat the last value) and a seasonal naive model
(repeat the value from 24 hours earlier).

#### Scenario: Seasonal naive repeats yesterday
- **WHEN** the seasonal naive model forecasts 48 hours
- **THEN** hours 1–24 equal the last 24 observed values, and hours 25–48 repeat them again

### Requirement: Single exponential smoothing
The system SHALL fit simple exponential smoothing (statsmodels) on the training data, with the
smoothing parameter estimated by maximum likelihood.

#### Scenario: Flat forecast
- **WHEN** single exponential smoothing forecasts 24 hours
- **THEN** all 24 forecast values are equal

### Requirement: Double exponential smoothing (Holt)
The system SHALL fit Holt's linear trend method, with a damped trend.

#### Scenario: Trend is used
- **WHEN** the model is fitted on a series with a clear upward trend
- **THEN** the forecast increases over the horizon

### Requirement: Triple exponential smoothing (Holt-Winters)
The system SHALL fit additive Holt-Winters with a seasonal period of 24 (from
`config.SEASON_LENGTH`).

#### Scenario: Daily season
- **WHEN** Holt-Winters is fitted on hourly data
- **THEN** its seasonal period is 24

### Requirement: Efficient refitting
The system SHALL estimate smoothing parameters once on training data (refit on train + validation
for the test run), then at each backtest origin update the model state with new observations
without re-estimating parameters.

#### Scenario: Parameters stay fixed during the backtest
- **WHEN** the backtest moves to a new origin
- **THEN** alpha, beta and gamma are the same as after the initial fit

### Requirement: Prediction intervals
The system SHALL provide q10 and q90 for the exponential smoothing models where statsmodels
supports it (simulation-based intervals are acceptable).

#### Scenario: Intervals are ordered
- **WHEN** a forecast with intervals is produced
- **THEN** q10 ≤ median ≤ q90 for every hour
