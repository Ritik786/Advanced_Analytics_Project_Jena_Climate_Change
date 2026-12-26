# testing-and-quality Specification

Owner: Ritik Advani · Reviewer: Shivam

## Purpose
Make the results reproducible and catch errors from AI-generated code early.

## Requirements

### Requirement: Tests for every capability
The system SHALL have pytest tests for every requirement in every spec, using small synthetic
data where possible, without the real dataset or GPU. The default suite (`pytest`) SHALL run in
under two minutes. Slow end-to-end tests (figure generation, script runs, loading Chronos-2) SHALL
carry the `slow` marker: they are skipped by default and run with `pytest -m slow` before
submission.

#### Scenario: Suite runs offline
- **WHEN** `pytest` is run on a fresh clone without data
- **THEN** all tests that do not need the real data pass, and data-dependent tests are skipped
  with a clear message

#### Scenario: Default suite is fast
- **WHEN** `pytest` is run without options
- **THEN** tests marked `slow` are skipped and the run finishes in under two minutes

#### Scenario: Slow suite before submission
- **WHEN** `pytest -m slow` is run before submission
- **THEN** only the slow tests run, and they pass

### Requirement: Fixed seeds
The system SHALL set the seed from `config.SEED` for numpy, Python `random`, PyTorch and LightGBM.

#### Scenario: Same result twice
- **WHEN** the same model is run twice on the same data
- **THEN** the forecasts are identical

### Requirement: Pinned versions
The system SHALL record exact package versions in `requirements.lock.txt` once the environment works.

#### Scenario: Lock file exists
- **WHEN** the final submission is prepared
- **THEN** `requirements.lock.txt` lists every installed package with its version

### Requirement: One-command pipeline
The system SHALL provide `scripts/run_all.py` that runs data preparation, the full backtest for
all models on 2016 and saves results and figures.

#### Scenario: Full reproduction
- **WHEN** `python scripts/run_all.py` is run on a machine with the data downloaded
- **THEN** `reports/results.csv` and all figures are regenerated

### Requirement: Sanity check against baseline
The system SHALL flag any model whose MAE at any horizon is below 50 % of the naive model's MAE at
the same horizon and evaluation period (`config.LEAKAGE_MAE_RATIO`), so it is reviewed for leakage
before results are reported.

#### Scenario: Suspicious result is flagged
- **WHEN** a model's MAE at some horizon is below half of Naive's MAE at that horizon
- **THEN** a warning is printed and every row of that model is marked "check for leakage" in the results table

#### Scenario: Plausible result is not flagged
- **WHEN** a model's MAE is at least half of Naive's at every horizon
- **THEN** it is not flagged

#### Scenario: No naive reference
- **WHEN** the results of an evaluation period contain no Naive model
- **THEN** a warning is printed and the rows are marked "not checked"
