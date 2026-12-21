# feature-engineering Specification

Owner: Shivam · Reviewer: Ritik Advani

## Purpose
Build the input features for the tabular models (LightGBM and SAP RPT-1) without ever using
information from after the forecast origin.

## Requirements

### Requirement: Lag features
The system SHALL create lagged temperature features for lags 0–24, 48 and 168 hours, where lag 0 is
the temperature at the forecast origin t itself. Because each hourly value summarises the hour
ending at its timestamp, the value at t is known at the origin.

#### Scenario: Lag is correct
- **WHEN** the lag-24 feature is created
- **THEN** its value at time t equals the temperature at t − 24 hours

#### Scenario: Lag 0 is the temperature at the origin
- **WHEN** the lag-0 feature is created for origin t
- **THEN** its value equals the temperature at t
- **AND** changing any temperature after t does not change it

### Requirement: Rolling statistics
The system SHALL create rolling mean and standard deviation of temperature over 24 and 168 hours,
computed only from values strictly before time t.

#### Scenario: Rolling window excludes the current value
- **WHEN** the 24-hour rolling mean is computed for time t
- **THEN** it uses the values from t − 24 to t − 1 only

### Requirement: Calendar features
The system SHALL add hour of day and day of year as sine/cosine pairs, plus day of week, describing
the target time t + h (not the origin t). Calendar values are fixed in advance, so this uses no
measurement from after the origin.

#### Scenario: Cyclical encoding
- **WHEN** hour of day is encoded
- **THEN** hour 23 and hour 0 have nearly the same sine/cosine values

#### Scenario: Calendar describes the target time
- **WHEN** the table for horizon h is built
- **THEN** the calendar features of row t equal the calendar features of time t + h

### Requirement: Lagged covariates only
The system SHALL add humidity, pressure and wind speed only as lagged values (lags 1 and 24),
never at the same time step as the target. The covariates and their short feature-name prefixes
(e.g. `rh`, `p`, `wv`) SHALL be configurable in `config.py`.

#### Scenario: No same-time covariates
- **WHEN** the feature table is built
- **THEN** no feature column contains a covariate value from time t itself

#### Scenario: Covariates come from config
- **WHEN** the feature table is built
- **THEN** its covariate columns are named `<prefix>_lag_<k>` for each configured covariate and lag

### Requirement: Direct multi-horizon targets
The system SHALL build training tables for direct forecasting, where the target is the temperature
h hours after the feature timestamp, for h in 1, 24 and 168.

#### Scenario: Target alignment
- **WHEN** the table for horizon 24 is built
- **THEN** the target at row t equals the temperature at t + 24 hours
- **AND** rows without a valid target are dropped

### Requirement: Complete rows only
The system SHALL drop warm-up rows whose features are not yet defined (the first 168 hours, needed
for the 168-hour lag and rolling window) and rows whose target hour was imputed during data
preparation.

#### Scenario: Warm-up rows are dropped
- **WHEN** a table is built from data starting at time s
- **THEN** its first row is at s + 168 hours and no feature value is missing

#### Scenario: Imputed targets are dropped
- **WHEN** the target hour t + h of a row was imputed
- **THEN** that row is not in the table

### Requirement: Leakage test
The system SHALL include a test that changes all values after a cut-off time and checks that no
feature at or before the cut-off changes.

#### Scenario: Future changes do not affect past features
- **WHEN** all temperatures after time c are set to 999
- **THEN** every feature value at times ≤ c is unchanged
