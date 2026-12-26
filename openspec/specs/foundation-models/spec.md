# foundation-models Specification

Owner: Ritik Advani · Reviewer: Shivam

## Purpose
The new methods not covered in class: Amazon Chronos-2 (time-series foundation model) and
SAP RPT-1-OSS (tabular foundation model), plus LightGBM as an ML benchmark. All implement the
common interface from the evaluation spec.

## Requirements

### Requirement: Chronos-2 univariate
The system SHALL forecast temperature with `amazon/chronos-2` via `Chronos2Pipeline` from the
`chronos-forecasting` package (version ≥ 2.0), zero-shot, using the history up to the origin as
context. The median is the point forecast; quantiles 0.1 and 0.9 give q10 and q90.

#### Scenario: Context ends at the origin
- **WHEN** Chronos-2 forecasts from an origin
- **THEN** the context passed to the model ends exactly at the origin timestamp

#### Scenario: Quantiles are ordered
- **WHEN** Chronos-2 returns a forecast
- **THEN** q10 ≤ median ≤ q90 for every hour

### Requirement: Chronos-2 with past covariates
The system SHALL also run Chronos-2 with humidity, pressure and wind speed as past-only
covariates (no future covariate values).

#### Scenario: No future covariates
- **WHEN** Chronos-2 is called with covariates
- **THEN** no covariate values after the origin are passed in

### Requirement: Context length
The system SHALL make the Chronos-2 context length configurable and choose it on the 2015
validation period from at least three options (512, 2048, 8192 hours), separately for the
univariate and the covariate variant, by the lowest 24-hour RMSE; ties go to the shorter context.
On CPU the tuning run MAY use the evaluation spec's coarser origin step (168 h).

#### Scenario: Tuned on validation only
- **WHEN** the context length is chosen
- **THEN** only 2015 results are used

#### Scenario: Selection by 24-hour RMSE
- **WHEN** the tuning results are compared
- **THEN** the context length with the lowest RMSE at horizon 24 is chosen, and other horizons do not change the choice

### Requirement: SAP RPT-1-OSS regression
The system SHALL forecast temperature with `SAP_RPT_OSS_Regressor` from `sap-rpt-1-oss`, using the
feature tables from the feature-engineering spec (one model per horizon). The context is a sample
of the most recent training rows (size configurable, default 2,000) so it fits in GPU memory:
at each origin, the `config.RPT_CONTEXT_SIZE` most recent feature-table rows whose target is known
at the origin and not imputed. RPT-1 gives point forecasts only.

#### Scenario: Context uses past rows only
- **WHEN** RPT-1 predicts at an origin
- **THEN** every context row has a target timestamp at or before the origin

#### Scenario: Same features as LightGBM
- **WHEN** RPT-1 predicts for a horizon
- **THEN** the context and query rows have exactly the LightGBM feature columns, and the query is the origin's row of the feature table

#### Scenario: Validation run on a GPU
- **WHEN** RPT-1 is backtested on 2015
- **THEN** it runs in `notebooks/rpt1_colab.ipynb` on a GPU with the 168-hour tuning origin step and writes `reports/results_rpt1.csv`

#### Scenario: No secrets in the notebook
- **WHEN** the Colab notebook needs a GitHub or Hugging Face token
- **THEN** it reads it from a Colab secret or asks for it at runtime; no token is stored in the notebook

### Requirement: LightGBM benchmark
The system SHALL train LightGBM regressors on the same feature tables as RPT-1 (one per horizon),
with a fixed seed and the number of trees chosen by early stopping. Training rows SHALL have
their target inside the training period and not imputed. For 2015 runs, early stopping SHALL
use Jul-Dec 2014 (`config.LGBM_STOPPING_FOR_VAL`); for the final 2016 run, 2015. Test-year
data SHALL be refused.

#### Scenario: Early stopping for 2015 runs
- **WHEN** LightGBM is trained for a 2015 backtest
- **THEN** trees are fitted on targets before July 2014 and early-stopped on Jul-Dec 2014 targets, then each model is refit on all 2009-2014 targets with that number of trees, and no 2015 data is used

#### Scenario: Early stopping for the final 2016 run
- **WHEN** LightGBM is trained for the 2016 test run
- **THEN** it is fitted on 2009-2014 and early-stopped on 2015 targets (`config.LGBM_STOPPING_FOR_TEST`)

#### Scenario: Same features as RPT-1
- **WHEN** LightGBM and RPT-1 are trained for a horizon
- **THEN** they use exactly the same feature columns

#### Scenario: Forecast at an origin
- **WHEN** LightGBM forecasts from an origin in the backtest
- **THEN** its features are computed from data up to the origin only and equal that origin's row of the feature table

### Requirement: Device handling
The system SHALL use a GPU when available and fall back to CPU, and log which device was used.

#### Scenario: CPU fallback
- **WHEN** no GPU is available
- **THEN** the models still run on CPU and a message says so
