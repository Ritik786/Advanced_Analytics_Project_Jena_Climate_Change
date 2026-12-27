"""One-command pipeline (spec: testing-and-quality, "One-command pipeline").

Steps, in order:
  1. data preparation           (scripts/prepare_data.py; needs data/raw, see download_data.py)
  2. EDA figures and tables     (scripts/run_eda.py)
  3. 2015 tuning runs           (run_backtest.py, run_lightgbm.py, run_chronos_tuning.py)
  4. final 2016 backtest of all models, origins every config.FINAL_ORIGIN_STEP hours

The test year 2016 is used only in step 4, and every choice step 4 uses was made on
2014-2015: the Chronos-2 context lengths (best univariate and best with covariates by
config.CHRONOS_SELECTION_HORIZON RMSE on the 2015 tuning run) and LightGBM's number of
trees (early stopping on 2015, config.LGBM_STOPPING_FOR_TEST). RPT-1 needs a GPU and
Hugging Face access to its checkpoint, so it is included only with --rpt.

Reads   data/raw/ (step 1), data/processed/jena_hourly.parquet
Writes  everything the step scripts write, plus for step 4:
        reports/results.csv (2016 rows), reports/results/backtest_test.csv,
        reports/backtest_test.md, reports/forecasts/20160101-20161231_*.parquet

Usage:
    python scripts/run_all.py                  # all steps (Chronos-2 is slow on CPU)
    python scripts/run_all.py --skip-tuning    # reuse the 2015 results in results.csv
    python scripts/run_all.py --no-chronos     # without Chronos-2
    python scripts/run_all.py --rpt            # also RPT-1 (GPU)
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.seeds import set_seeds  # noqa: E402
from jena_forecast.backtest import (  # noqa: E402
    append_results,
    backtest,
    flag_leakage,
    results_markdown,
    save_forecasts,
)
from jena_forecast.baselines import all_baselines  # noqa: E402
from jena_forecast.foundation import Chronos2, LightGBMDirect, RPT1Direct, choose_context  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
PREPARATION = ["prepare_data", "run_eda"]
TUNING = ["run_backtest", "run_lightgbm", "run_chronos_tuning"]


def run_script(name: str) -> int:
    """Run scripts/<name>.py's main() in this process; its return code (0 = success)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved_argv = sys.argv
    sys.argv = [f"{name}.py"]  # the step scripts take no options here
    try:
        return module.main() or 0
    finally:
        sys.argv = saved_argv


def tuning_results(results: pd.DataFrame) -> pd.DataFrame:
    """The 2015 rows of results.csv: the only results step 4 may base a choice on."""
    start = pd.to_datetime(results["period_start"])
    end = pd.to_datetime(results["period_end"])
    return results[(start == config.VAL_START) & (end == config.VAL_END)]


def chosen_chronos(results: pd.DataFrame, pipeline=None) -> list[Chronos2]:
    """Chronos-2 with the context length chosen on 2015: best univariate, best with covariates."""
    rows = tuning_results(results)
    rows = rows[rows["origin_step"] == config.TUNING_ORIGIN_STEP]
    if not rows["model"].str.startswith("Chronos2").any():
        raise ValueError("No 2015 Chronos-2 tuning results; run scripts/run_chronos_tuning.py "
                         "first or pass --no-chronos.")
    best, _ = choose_context(rows)
    return [Chronos2(int(r.context_length), use_covariates=r.variant == "with covariates",
                     pipeline=pipeline) for r in best.itertuples()]


def final_models(hourly: pd.DataFrame, results: pd.DataFrame, chronos: bool = True,
                 rpt: bool = False, pipeline=None, regressor=None) -> list:
    stop_start, stop_end = config.LGBM_STOPPING_FOR_TEST
    models = [*all_baselines(), LightGBMDirect(hourly.loc[stop_start:stop_end])]
    if chronos:
        models += chosen_chronos(results, pipeline)
    if rpt:
        models.append(RPT1Direct(regressor=regressor))
    return models


def final_run(chronos: bool = True, rpt: bool = False, pipeline=None, regressor=None) -> pd.DataFrame:
    """Step 4: backtest all models on 2016 and save results, forecasts and a report."""
    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    results_so_far = pd.read_csv(config.RESULTS_CSV) if config.RESULTS_CSV.exists() else pd.DataFrame(
        columns=["model", "horizon", "period_start", "period_end", "origin_step"])
    models = final_models(hourly, results_so_far, chronos, rpt, pipeline, regressor)
    step = config.FINAL_ORIGIN_STEP
    print(f"Final 2016 run: {', '.join(m.name for m in models)}; origins every {step} h.", flush=True)
    results, forecasts = backtest(models, hourly, config.TEST_START, config.TEST_END,
                                  allow_test=True, origin_step=step)
    results = flag_leakage(results)
    save_forecasts(forecasts, config.TEST_START, config.TEST_END, step)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.TEST_BACKTEST_CSV, index=False)
    report = results_markdown(results, config.TEST_START, config.TEST_END).replace(
        "# Backtest results", "# Final evaluation (2016)", 1)
    config.TEST_BACKTEST_REPORT.write_text(report, encoding="utf-8")
    append_results(results, config.RESULTS_CSV, config.TEST_START, config.TEST_END)
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))
    return results


def main(argv: list[str] | None = None, pipeline=None, regressor=None) -> int:
    set_seeds()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run the whole pipeline.")
    parser.add_argument("--skip-tuning", action="store_true", help="reuse the 2015 results")
    parser.add_argument("--no-chronos", action="store_true", help="leave out Chronos-2")
    parser.add_argument("--rpt", action="store_true", help="also RPT-1 (needs a GPU and HF access)")
    args = parser.parse_args(argv)

    steps = list(PREPARATION)
    if not args.skip_tuning:
        steps += [s for s in TUNING if not (args.no_chronos and s == "run_chronos_tuning")]
    for name in steps:
        t0 = time.time()
        print(f"== {name}", flush=True)
        code = run_script(name)
        if code:
            print(f"{name} failed (exit code {code}); stopping.")
            return code
        print(f"== {name} done in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    print("== final 2016 backtest", flush=True)
    final_run(chronos=not args.no_chronos, rpt=args.rpt, pipeline=pipeline, regressor=regressor)
    print(f"== final 2016 backtest done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
