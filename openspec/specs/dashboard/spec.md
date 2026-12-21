# dashboard Specification

Owner: Shivam · Reviewer: Ritik Advani

## Purpose
A simple Streamlit app to show the results during the presentation. It only reads saved results;
it never trains models.

## Requirements

### Requirement: Read saved results only
The system SHALL read `reports/results.csv` and saved forecast files from `reports/forecasts/`,
and SHALL NOT train or run models.

#### Scenario: Fast start
- **WHEN** the app starts
- **THEN** it loads in under 10 seconds on a laptop

### Requirement: Model and horizon selection
The system SHALL let the user choose one or more models and a horizon (1, 24 or 168 hours).

#### Scenario: Selection updates views
- **WHEN** the user changes the horizon
- **THEN** the plot and the error table update

### Requirement: Actual vs. forecast plot
The system SHALL plot actual temperature against the selected models' forecasts for a chosen
week of 2016, with the q10–q90 band where available.

#### Scenario: Interval band
- **WHEN** Chronos-2 is selected
- **THEN** its q10–q90 band is shown as a shaded area

### Requirement: Error table
The system SHALL show RMSE, MAE and MASE for the selected models and horizon, sorted from best
to worst RMSE, with the best value highlighted.

#### Scenario: Sorted table
- **WHEN** the table is shown
- **THEN** the model with the lowest RMSE is in the first row

### Requirement: Run command
The system SHALL start with `streamlit run src/jena_forecast/dashboard.py`.

#### Scenario: Documented start
- **WHEN** someone reads the README
- **THEN** they find this command
