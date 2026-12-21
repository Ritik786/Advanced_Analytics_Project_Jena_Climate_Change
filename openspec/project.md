# Project Context

## Purpose
Forecast hourly air temperature in Jena 1, 24 and 168 hours ahead, and find out whether pretrained
foundation models (Amazon Chronos-2, SAP RPT-1-OSS) beat the exponential smoothing methods taught
in class. Business context: temperature drives heat and gas demand for utilities such as Enervie
or Stadtwerke Münster.

## Tech Stack
- Python 3.11
- pandas, numpy, scipy, statsmodels, scikit-learn, LightGBM
- chronos-forecasting (Chronos-2), sap-rpt-1-oss, PyTorch
- Streamlit + Plotly for the dashboard
- pytest for tests

## Project Conventions

### Code Style
- Code in `src/jena_forecast/`, one module per capability.
- All settings in `src/jena_forecast/config.py`.
- Type hints and short docstrings on public functions.

### Testing Strategy
- Every requirement in a spec has at least one pytest test.
- Tests use small synthetic data where possible, so they run fast without the real dataset.

### Git Workflow
- Specs and implementation are committed separately.
- Commit messages: `spec: ...`, `feat: ...`, `test: ...`, `fix: ...`, `docs: ...`.
- Every change is reviewed by the other team member before it is merged.

## Domain Context
- Data: Jena Climate 2009–2016, 10-minute readings, 14 variables, resampled to hourly.
- Split: train 2009–2014, validation/tuning 2015, test 2016.
- Baselines from class: single, double (Holt), triple (Holt-Winters) exponential smoothing.
- Metrics: RMSE, MAE, MASE (scaled by seasonal naive), interval coverage.

## Important Constraints
- No data leakage: nothing after the forecast origin may be used.
- 2016 is never used for tuning.
- Season length for hourly data is 24.

## Team
- Ritik Advani: data-preparation, foundation-models, evaluation, testing-and-quality
- Shivam: exploratory-analysis, feature-engineering, baseline-models, dashboard
