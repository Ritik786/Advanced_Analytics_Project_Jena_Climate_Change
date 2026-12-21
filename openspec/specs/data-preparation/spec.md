# data-preparation Specification

Owner: Ritik Advani · Reviewer: Shivam

## Purpose
Turn the raw 10-minute Jena Climate CSV into a clean, hourly time series with a fixed
train / validation / test split that every other capability uses.

## Requirements

### Requirement: Load raw data
The system SHALL load `data/raw/jena_climate_2009_2016.csv` and parse the `Date Time` column
with the format `%d.%m.%Y %H:%M:%S` into a sorted `DatetimeIndex`.

#### Scenario: Timestamps are parsed and sorted
- **WHEN** the raw CSV is loaded
- **THEN** the result has a `DatetimeIndex` that is sorted in ascending order
- **AND** no rows are lost during parsing

### Requirement: Remove duplicate timestamps
The system SHALL drop rows with duplicate timestamps, keeping the first occurrence, and report
how many were dropped.

#### Scenario: Duplicates are removed
- **WHEN** the data contains two rows with the same timestamp
- **THEN** only the first row is kept
- **AND** the number of dropped rows is logged

### Requirement: Fix invalid sensor values
The system SHALL replace the missing-value code `-9999` (found in the wind speed columns
`wv (m/s)` and `max. wv (m/s)`) with missing values (NaN) before any resampling.

#### Scenario: -9999 does not survive
- **WHEN** a wind speed value is -9999
- **THEN** it is replaced with NaN
- **AND** no column in the cleaned data contains -9999

### Requirement: Resample to hourly
The system SHALL resample all numeric columns to hourly means and produce a continuous hourly
index from the first to the last hour, with no gaps.

#### Scenario: Continuous hourly index
- **WHEN** the data is resampled
- **THEN** the difference between every two consecutive timestamps is exactly one hour

### Requirement: Fill short gaps only
The system SHALL fill missing hourly values by time-based linear interpolation for gaps of up to
6 hours, and SHALL report longer gaps instead of filling them silently.

#### Scenario: Short gap is filled
- **WHEN** a value is missing for 3 consecutive hours
- **THEN** the gap is filled by linear interpolation

#### Scenario: Long gap is reported
- **WHEN** a value is missing for more than 6 consecutive hours
- **THEN** the gap is listed in the data-quality report

### Requirement: Plausibility checks
The system SHALL check that temperature lies between -30 and 40 °C and wind speed is not
negative, and SHALL fail with a clear error if a value is outside these ranges after cleaning.

#### Scenario: Implausible value stops the pipeline
- **WHEN** a cleaned temperature value is 55 °C
- **THEN** the pipeline raises an error naming the column and timestamp

### Requirement: Time-ordered split
The system SHALL split the hourly data into train (2009–2014), validation (2015) and test (2016)
using the dates in `config.py`, without shuffling.

#### Scenario: No overlap between splits
- **WHEN** the data is split
- **THEN** the last train timestamp is before the first validation timestamp
- **AND** the last validation timestamp is before the first test timestamp

### Requirement: Save processed data
The system SHALL save the cleaned hourly data to `data/processed/jena_hourly.parquet` and write a
short data-quality report (rows before/after, duplicates dropped, -9999 values fixed, gaps filled,
long gaps) to `reports/data_quality.md`.

#### Scenario: Pipeline can be re-run
- **WHEN** the preparation script is run twice
- **THEN** both runs produce identical output files
