# Forecasting hourly temperature in Jena

University forecasting project by **Ritik Advani** and **Shivam**.

We forecast the hourly air temperature `T (degC)` from the
[Jena Climate 2009–2016](https://www.bgc-jena.mpg.de/wetter/) dataset (Max Planck Institute
for Biogeochemistry; 10-minute readings, resampled to hourly).

| Setting | Value |
|---|---|
| Target | `T (degC)` |
| Horizons | 1 h, 24 h, 168 h |
| Train | 2009–2014 |
| Tune (validation) | 2015 |
| Test (final evaluation only) | 2016 |
| Season length | 24 (daily cycle) |
| Random seed | 42 |

All settings live in [src/jena_forecast/config.py](src/jena_forecast/config.py).

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python scripts/download_data.py   # fetches the dataset into data/raw/
pytest
```

## Dashboard

```bash
streamlit run src/jena_forecast/dashboard.py
```

It only reads saved results (`reports/results.csv`, `reports/results_rpt1.csv` if present,
and the forecast files in `reports/forecasts/` written by the `scripts/run_*.py` backtests);
it never trains a model. Models without saved results are not listed.

## Layout

```
data/raw/           downloaded dataset (not committed)
data/processed/     derived data (not committed)
src/jena_forecast/  project package
scripts/            command-line entry points
tests/              pytest suite
notebooks/          exploration
reports/figures/    generated plots
docs/               notes, including the AI usage log (docs/ai-log.md)
openspec/           specifications and change proposals (OpenSpec)
```

## Working rules

See [CLAUDE.md](CLAUDE.md). In short: follow the specs, no data leakage, never use 2016 for
tuning, and test everything.
