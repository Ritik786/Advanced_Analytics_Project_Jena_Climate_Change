# CLAUDE.md

Project: **Forecasting hourly temperature in Jena** (Jena Climate 2009–2016).
Team: Ritik Advani and Shivam.

## Working rules

1. **Follow the specs.** Specifications live in `openspec/`. Read the relevant spec before
   changing code; if a change is not covered, propose it through OpenSpec first rather than
   improvising.
2. **No data leakage.** Features, scalers, imputers and model fits may only use information
   available at forecast time and only from the training window. No centred rolling windows,
   no back-filling across split boundaries, no fitting on validation/test data.
3. **Splits are fixed:** train 2009–2014, tune 2015, test 2016.
   **Never use 2016 for tuning,** model selection or any decision; it is touched only for the
   final evaluation.
4. **Season length is 24** (hourly data, daily cycle). Horizons are 1, 24 and 168 hours.
5. **All settings come from `src/jena_forecast/config.py`.** Don't hard-code paths, dates,
   horizons, season length or the seed (42) elsewhere.
6. **Tests for everything.** Every new function or behaviour gets a pytest test in `tests/`.
   Run `pytest` before declaring work done and report the result honestly.
7. **Never commit.** Do not run `git commit`, `git push` or anything that changes git history.
   The team reviews and commits themselves.
8. **Log AI mistakes** in `docs/ai-log.md`.

## Commands

```bash
.venv\Scripts\activate             # Windows
python scripts/download_data.py    # get the data into data/raw/
pytest                             # run tests (pytest finds src/ via pyproject.toml)
```
