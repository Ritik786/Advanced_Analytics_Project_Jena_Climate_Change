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
it never trains a model. Models without saved results are not listed. It is served on
`localhost` only (`.streamlit/config.toml`), so start it from the project root.

## How to reproduce

1. **Install** (Python 3.11). `requirements.lock.txt` pins the exact versions used; it was
   made on Windows and includes Windows-only packages (e.g. `pywinpty`), so on Linux or
   Colab install `requirements.txt` instead:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate                 # macOS / Linux: source .venv/bin/activate
   pip install -r requirements.lock.txt   # or requirements.txt for the latest versions
   pip install -e .
   ```
2. **Download the data** into `data/raw/`: `python scripts/download_data.py`
3. **Run the scripts**, in this order (all seeded with `config.SEED`):
   ```bash
   python scripts/prepare_data.py         # hourly data + reports/data_quality.md
   python scripts/run_eda.py              # EDA figures and tables
   python scripts/run_backtest.py         # 2015: baselines
   python scripts/run_lightgbm.py         # 2015: LightGBM
   python scripts/run_chronos_tuning.py   # 2015: Chronos-2 context lengths (slow on CPU)
   python scripts/leakage_audit.py        # future-perturbation leakage audit
   python scripts/run_all.py              # all of the above, then the final 2016 backtest
   ```
   `run_all.py --skip-tuning` reuses the 2015 results; `--no-chronos` leaves out Chronos-2;
   `--final-only` runs only the final step. The 2016 test year is used only in that step, with
   the settings frozen in `config.py` beforehand. It ends with `scripts/final_report.py`, which
   builds `reports/results_final.csv`, `reports/final_report.md` (with the Diebold-Mariano
   tests), `reports/figures/results_by_horizon.png` and `reports/figures/example_week.png` from
   saved files only.
4. **RPT-1 on Colab** (it needs a GPU): open `notebooks/rpt1_colab.ipynb` in Colab with a GPU
   runtime, add the Colab secrets `GITHUB_TOKEN` (read-only) and `HF_TOKEN` (read, with access
   to the gated `SAP/sap-rpt-1-oss` model), and run all cells. Put the downloaded
   `results_rpt1.csv` into `reports/` and the `...RPT-1.parquet` file into `reports/forecasts/`.
   Section 7 of the notebook is the 2016 RPT-1 run (`run_rpt1.py --final`): put its files into
   `reports/`, `reports/results/` and `reports/forecasts/` as the notebook says, then run
   `python scripts/final_report.py` to add RPT-1 to the final results.
5. **Start the dashboard**: `streamlit run src/jena_forecast/dashboard.py`
6. **Test**: `pytest` (default suite, under two minutes) and `pytest -m slow` before submission.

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
