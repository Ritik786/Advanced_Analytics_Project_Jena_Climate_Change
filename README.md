<div align="center">

# Forecasting Hourly Temperature in Jena

**Do pretrained foundation models beat the exponential smoothing methods from class?**
A leakage-audited comparison on eight years of weather data, 1, 24 and 168 hours ahead.

*Advanced Analytics · FH SWF* · Team: **Ritik Advani** and **Shivam**

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-340%20passed-brightgreen?logo=pytest&logoColor=white)
![OpenSpec](https://img.shields.io/badge/spec--driven-OpenSpec%20%288%20specs%29-6f42c1)
![Leakage audit](https://img.shields.io/badge/leakage%20audit-passed-success)

</div>

---

## At a glance

- **LightGBM is the best model overall.** It has the lowest RMSE at all three horizons on the 2016 test year (0.424 / 2.767 / 3.894 °C at 1 / 24 / 168 h).
- **Chronos-2 beats the class methods.** The zero-shot Chronos-2 model is second at 24 h and 168 h. Diebold–Mariano tests show it beats Holt-Winters and Naive at both horizons (p = 0.030 and 0.034 at 24 h, p < 0.001 at 168 h). The 24-hour results would not survive a correction for the four tests.
- **RPT-1 helps only at short range.** SAP RPT-1 is close to Chronos-2 at 1 hour (MAE 0.337 vs 0.327 °C) but no better than Naive at 24 h and 168 h.
- **No leakage.** A future-perturbation audit caught a real leak in LightGBM's early stopping, which was fixed and re-audited. On 2016, no model is flagged by the leakage rule.

## Results: 2016 test year

Forecast origins every 24 h at 00:00, the same for every model, with 363 scored hours per horizon. Errors in °C; **bold** marks the best value in each column.

| Model | Type | 1 h MAE | 1 h RMSE | 24 h MAE | 24 h RMSE | 168 h MAE | 168 h RMSE |
|---|---|--:|--:|--:|--:|--:|--:|
| LightGBM | ML benchmark | 0.305 | **0.424** | **2.114** | **2.767** | **3.092** | **3.894** |
| Chronos-2 (univariate) | Foundation | 0.327 | 0.449 | 2.195 | 2.859 | 3.614 | 4.538 |
| Chronos-2 (+ covariates) | Foundation | 0.339 | 0.454 | 2.158 | 2.822 | 3.609 | 4.566 |
| RPT-1 | Foundation | 0.337 | 0.516 | 2.332 | 3.069 | 4.169 | 5.230 |
| Holt (damped) | Class | **0.304** | 0.443 | 3.398 | 4.249 | 4.565 | 5.880 |
| Holt-Winters (m = 24) | Class | 0.489 | 0.623 | 2.251 | 2.971 | 4.179 | 5.270 |
| SES | Class | 0.547 | 0.721 | 2.249 | 2.968 | 4.146 | 5.229 |
| Naive | Baseline | 0.547 | 0.721 | 2.249 | 2.968 | 4.146 | 5.229 |
| Seasonal Naive (m = 24) | Baseline | 2.301 | 3.036 | 2.249 | 2.968 | 4.146 | 5.229 |

MASE, interval coverage and the Diebold–Mariano details are in [reports/final_report.md](reports/final_report.md) and [reports/results_final.csv](reports/results_final.csv).

![MAE by horizon, 2016](reports/figures/results_by_horizon.png)

![Forecasts from Monday 4 July 2016 for the next 168 hours](reports/figures/example_week.png)

<sub>Example week: forecasts from Monday 4 July 2016, 00:00. LightGBM and RPT-1 forecast the three horizons directly, so they appear as points.</sub>

## How it works

```mermaid
flowchart LR
    A[Jena Climate<br/>10-min readings<br/>2009–2016] --> B[Preparation<br/>hourly resampling,<br/>gap filling + flags]
    B --> C[Features<br/>lags, rolling means,<br/>calendar, covariates]
    B --> D[Models]
    C --> D
    D --> E[Rolling-origin<br/>backtest]
    E --> F[Metrics<br/>RMSE · MAE · MASE<br/>coverage]
    F --> G[Streamlit<br/>dashboard]
```

| Model | Group | How it forecasts |
|---|---|---|
| Naive | Baseline | Repeats the last observed value |
| Seasonal Naive | Baseline | Value one or more days (24 h) earlier |
| SES | Class | Simple exponential smoothing, α by maximum likelihood |
| Holt (damped) | Class | Holt's linear trend with a damped trend |
| Holt-Winters | Class | Additive Holt-Winters, season length 24 |
| LightGBM | New: ML benchmark | One direct regressor per horizon on lag, rolling, calendar and covariate features |
| Chronos-2 | New: foundation | Amazon's pretrained model, zero-shot; univariate or with past humidity, pressure and wind |
| RPT-1 | New: foundation | SAP's tabular in-context model; 2,000 most recent feature rows as context, one prediction per horizon |

## Evaluation design

| | |
|---|---|
| **Target** | Air temperature `T (degC)`, hourly |
| **Split** | Train **2009–2014** · tune **2015** · test **2016** (final evaluation only) |
| **Horizons** | 1 h, 24 h, 168 h |
| **Origins** | 2015: hourly for the baselines and LightGBM, every 168 h for Chronos-2 and RPT-1 (compute cost) · 2016: every 24 h at 00:00 for all models |
| **Metrics** | RMSE, MAE, MASE (scaled by the 2009–2014 seasonal naive), q10–q90 interval coverage |
| **Significance** | Diebold–Mariano, squared loss, HLN correction, two-sided |
| **Season length · seed** | 24 · 42 |

**Settings frozen before the test run.** Every choice was made on 2014–2015 and committed before 2016 was touched (commit *"chore: freeze final settings before test run"*). These choices were the Chronos-2 context length (2,048 h, picked from 512 / 2,048 / 8,192), the LightGBM parameters, the RPT-1 context size, the daily origins and the example week. For the test run, the smoothing models were refit on 2009–2015, and LightGBM used 2015 for early stopping. Nothing was changed after the 2016 results were seen.

## Quality and AI control

This project was built with **spec-driven agentic coding**. Each capability has a specification in [openspec/specs/](openspec/specs/) (data preparation, exploratory analysis, feature engineering, baseline models, foundation models, evaluation, dashboard, testing and quality). The AI assistant implements against the spec, and changes not covered by a spec are proposed through [OpenSpec](https://github.com/Fission-AI/OpenSpec) first. The working rules are in [CLAUDE.md](CLAUDE.md).

- **354 pytest tests.** All 340 in the default suite pass, and it finishes in under two minutes. The other 14 are marked `slow`. A traceability test checks that every spec requirement is named in a test.
- **Leakage audit** ([reports/leakage_audit.md](reports/leakage_audit.md)). Every value after a cut-off is shifted by +25 and the models are rebuilt; no forecast made at or before the cut-off may change.
  - **Caught:** LightGBM originally used 2015 for early stopping, so later 2015 targets chose its number of trees. Its forecasts changed by up to 1.48 °C.
  - **Fixed:** the trees are now chosen on held-out Jul–Dec 2014, then the model is refit on 2009–2014. This moved its 2015 MAE by only 0.003–0.011 °C, and it now passes with zero change.
  - **RPT-1** needs a GPU, so its full input pipeline was audited with a stand-in regressor. It also passed with zero change.
- **Leakage rule.** A model is flagged if its MAE at any horizon is below 50% of Naive's; a flag means treat it as leakage until proven otherwise. No model is flagged on 2016.
- **AI log.** Every notable AI mistake, how it was caught and how it was fixed is in [docs/ai-log.md](docs/ai-log.md).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py        # fetches the dataset into data/raw/
pytest                                 # default suite, under two minutes
streamlit run src/jena_forecast/dashboard.py
```

The dashboard only reads saved results (`reports/results.csv`, `reports/results_rpt1.csv` if present, and `reports/forecasts/`), and never trains a model. It is served on `localhost` only (`.streamlit/config.toml`), so start it from the project root.

## How to reproduce

<details>
<summary><b>Full pipeline, step by step</b></summary>

1. **Install** (Python 3.11). `requirements.lock.txt` pins the exact versions used. It was made on Windows and includes Windows-only packages (e.g. `pywinpty`), so on Linux or Colab install `requirements.txt` instead:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate                 # macOS / Linux: source .venv/bin/activate
   pip install -r requirements.lock.txt   # or requirements.txt for the latest versions
   pip install -e .
   ```
2. **Download the data** into `data/raw/`: `python scripts/download_data.py`
3. **Run the scripts** in this order (all seeded with `config.SEED`):
   ```bash
   python scripts/prepare_data.py         # hourly data + reports/data_quality.md
   python scripts/run_eda.py              # EDA figures and tables
   python scripts/run_backtest.py         # 2015: baselines
   python scripts/run_lightgbm.py         # 2015: LightGBM
   python scripts/run_chronos_tuning.py   # 2015: Chronos-2 context lengths (slow on CPU)
   python scripts/leakage_audit.py        # future-perturbation leakage audit
   python scripts/run_all.py              # all of the above, then the final 2016 backtest
   ```
   Options for `run_all.py`:
   - `--skip-tuning` reuses the 2015 results;
   - `--no-chronos` leaves out Chronos-2;
   - `--final-only` runs only the final step.

   The 2016 test year is used only in the final step, with the settings frozen in `config.py` beforehand. That step ends with `scripts/final_report.py`, which builds the final results table, the report with the Diebold–Mariano tests, and both figures from saved files only.
4. **RPT-1 on Colab** (it needs a GPU):
   - Open `notebooks/rpt1_colab.ipynb` in Colab with a GPU runtime.
   - Add the Colab secrets `GITHUB_TOKEN` (read-only) and `HF_TOKEN` (read, with access to the gated `SAP/sap-rpt-1-oss` model), then run all cells.
   - Put the downloaded `results_rpt1.csv` into `reports/` and the `...RPT-1.parquet` file into `reports/forecasts/`.
   - Section 7 of the notebook is the 2016 RPT-1 run (`run_rpt1.py --final`). Put its files into `reports/`, `reports/results/` and `reports/forecasts/` as the notebook says, then run `python scripts/final_report.py` to add RPT-1 to the final results.
5. **Start the dashboard**: `streamlit run src/jena_forecast/dashboard.py`
6. **Test**: `pytest` (default suite, under two minutes), and `pytest -m slow` before submission.

All settings (paths, dates, horizons, season length, seed, model settings) live in [src/jena_forecast/config.py](src/jena_forecast/config.py).

</details>

## Repository structure

```
src/jena_forecast/   package: data, features, baselines, foundation models, backtest, stats, dashboard
scripts/             command-line entry points (prepare, EDA, backtests, leakage audit, run_all, final report)
tests/               pytest suite (354 tests)
notebooks/           rpt1_colab.ipynb: RPT-1 runs on a Colab GPU
reports/             results tables, reports, figures/ and saved forecasts/
openspec/            specifications (specs/) and change proposals (changes/)
docs/ai-log.md       log of AI mistakes and decisions
data/                raw/ and processed/ (not committed)
```

## Data and references

**Data:** Jena Climate 2009–2016: 10-minute readings of 14 variables from the weather station of the [Max Planck Institute for Biogeochemistry](https://www.bgc-jena.mpg.de/wetter/) in Jena, resampled to hourly. Also on [Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate). `scripts/download_data.py` fetches the same `jena_climate_2009_2016.csv` file from a mirror set in `config.DATA_URL`.

**References**
- Ansari, A. F. et al. (2024). *Chronos: Learning the Language of Time Series.* [arXiv:2403.07815](https://arxiv.org/abs/2403.07815)
- Ansari, A. F. et al. (2025). *Chronos-2: From Univariate to Universal Forecasting.* [arXiv:2510.15821](https://arxiv.org/abs/2510.15821) · model: [amazon/chronos-2](https://huggingface.co/amazon/chronos-2)
- Spinaci, M., Polewczyk, M., Schambach, M. & Thelin, S. (2025). *ConTextTab: A Semantics-Aware Tabular In-Context Learner* (released as SAP RPT-1-OSS). [arXiv:2506.10707](https://arxiv.org/abs/2506.10707) · model: [SAP/sap-rpt-1-oss](https://huggingface.co/SAP/sap-rpt-1-oss)
- Hyndman, R. J. & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. [otexts.com/fpp3](https://otexts.com/fpp3/)
