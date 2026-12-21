# exploratory-analysis Specification

Owner: Shivam · Reviewer: Ritik Advani

## Purpose
Understand the structure of the hourly temperature series (trend, daily and yearly seasonality,
autocorrelation, relation to other variables) so the model settings are based on evidence.
Uses the training period (2009–2014) only.

## Requirements

### Requirement: Training data only
The system SHALL run all exploratory analysis on the training period only, never on validation
or test data.

#### Scenario: Test data is not touched
- **WHEN** any exploratory function is called
- **THEN** the data it uses ends on or before the last training timestamp

### Requirement: Overview plots
The system SHALL produce and save to `reports/figures/`:
a plot of the full hourly temperature series, a plot of one example week, and the average
temperature by hour of day and by month.

#### Scenario: Figures are created
- **WHEN** the analysis is run
- **THEN** the four figures exist as PNG files with axis labels and units (°C)

### Requirement: Seasonal decomposition
The system SHALL perform an STL decomposition of hourly temperature with a period of 24 and save
the trend, seasonal and residual components as a figure.

#### Scenario: Daily period is used
- **WHEN** the STL decomposition runs on hourly data
- **THEN** it uses a period of 24 (from `config.SEASON_LENGTH`)

### Requirement: Autocorrelation
The system SHALL plot the ACF and PACF of hourly temperature for lags up to 168 hours (one week)
and save them as figures.

#### Scenario: Daily peak is visible
- **WHEN** the ACF is computed
- **THEN** the figure covers lags 0 to 168 hours

### Requirement: Stationarity tests
The system SHALL run ADF and KPSS tests on the temperature series and report the test statistics
and p-values in `reports/eda_summary.md`.

#### Scenario: Results are reported
- **WHEN** the analysis finishes
- **THEN** the summary file contains both test results with a one-line interpretation each

### Requirement: Correlation with covariates
The system SHALL compute the correlation between temperature and humidity, pressure and wind
speed, both at lag 0 and with the covariate lagged by 1, 24 and 168 hours, and save it as a table.

#### Scenario: Lagged correlations are included
- **WHEN** the correlation table is created
- **THEN** it contains values for lags 0, 1, 24 and 168 for each covariate
