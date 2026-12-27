"""One-command pipeline (spec: testing-and-quality, "One-command pipeline").

Steps, in order:
  1. data preparation           (scripts/prepare_data.py; needs data/raw, see download_data.py)
  2. EDA figures and tables     (scripts/run_eda.py)
  3. 2015 tuning runs           (run_backtest.py, run_lightgbm.py, run_chronos_tuning.py)
  4. final 2016 backtest of all models, origins every config.FINAL_ORIGIN_STEP hours

The test year 2016 is used only in step 4, and every choice step 4 uses was made on
2014-2015 and frozen in config before the test run: the Chronos-2 context lengths
(config.CHRONOS_FINAL_CONTEXT, best by config.CHRONOS_SELECTION_HORIZON RMSE on the 2015
tuning run) and LightGBM's number of trees (early stopping on 2015,
config.LGBM_STOPPING_FOR_TEST). RPT-1 needs a GPU and
Hugging Face access to its checkpoint, so it is included only with --rpt.

Reads   data/raw/ (step 1), data/processed/jena_hourly.parquet
Writes  everything the step scripts write, plus for step 4:
        reports/results.csv (2016 rows), reports/results/backtest_test.csv,
        reports/backtest_test.md, reports/forecasts/20160101-20161231_*.parquet,
        reports/results/es_params_test.csv, reports/results/example_week_paths.parquet,
        and the final report (scripts/final_report.py)

Usage:
    python scripts/run_all.py                  # all steps (Chronos-2 is slow on CPU)
    python scripts/run_all.py --skip-tuning    # reuse the 2015 results in results.csv
    python scripts/run_all.py --no-chronos     # without Chronos-2
    python scripts/run_all.py --rpt            # also RPT-1 (GPU)
    python scripts/run_all.py --final-only     # only step 4 (then scripts/final_report.py)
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
    forecast_path,
    results_markdown,
    save_forecasts,
)
from jena_forecast.baselines import _ExpSmoothing, all_baselines  # noqa: E402
from jena_forecast.foundation import Chronos2, LightGBMDirect, RPT1Direct  # noqa: E402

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


def chosen_chronos(pipeline=None) -> list[Chronos2]:
    """Chronos-2 with the context lengths frozen in config.CHRONOS_FINAL_CONTEXT (chosen on 2015)."""
    return [Chronos2(ctx, use_covariates=variant == "with covariates", pipeline=pipeline)
            for variant, ctx in config.CHRONOS_FINAL_CONTEXT.items()]


def final_models(hourly: pd.DataFrame, chronos: bool = True, rpt: bool = False,
                 pipeline=None, regressor=None) -> list:
    stop_start, stop_end = config.LGBM_STOPPING_FOR_TEST
    models = [*all_baselines(), LightGBMDirect(hourly.loc[stop_start:stop_end])]
    if chronos:
        models += chosen_chronos(pipeline)
    if rpt:
        models.append(RPT1Direct(regressor=regressor))
    return models


def es_fit_ends(models) -> dict:
    """Smoothing parameters are refit on 2009-2015 for the test run (baseline-models spec);
    the other models keep their own fit (LightGBM 2009-2014 with early stopping on 2015)."""
    return {m.name: config.ES_FIT_END_FOR_TEST for m in models if isinstance(m, _ExpSmoothing)}


def es_parameters(models) -> pd.DataFrame:
    return pd.DataFrame([{"model": m.name, "alpha": m.alpha, "beta": m.beta, "gamma": m.gamma,
                          "phi": m.params.get("phi"), "fit_end": str(config.ES_FIT_END_FOR_TEST)}
                         for m in models if isinstance(m, _ExpSmoothing)])


def final_run(chronos: bool = True, rpt: bool = False, pipeline=None, regressor=None) -> pd.DataFrame:
    """Step 4: backtest all models on 2016 (the same daily origins for every model), save
    results, forecasts, the example-week forecast paths and the final report."""
    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    models = final_models(hourly, chronos, rpt, pipeline, regressor)
    step = config.FINAL_ORIGIN_STEP
    print(f"Final 2016 run: {', '.join(m.name for m in models)}; origins every {step} h.", flush=True)
    results, forecasts = backtest(models, hourly, config.TEST_START, config.TEST_END,
                                  allow_test=True, origin_step=step, fit_ends=es_fit_ends(models))
    results = flag_leakage(results)
    save_forecasts(forecasts, config.TEST_START, config.TEST_END, step)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.TEST_BACKTEST_CSV, index=False)
    es_parameters(models).to_csv(config.ES_PARAMS_TEST_CSV, index=False)
    paths = pd.concat([forecast_path(m, hourly, config.FINAL_EXAMPLE_ORIGIN) for m in models],
                      ignore_index=True)
    paths.to_parquet(config.EXAMPLE_WEEK_PATHS, index=False)
    report = results_markdown(results, config.TEST_START, config.TEST_END).replace(
        "# Backtest results", "# Final evaluation (2016)", 1)
    config.TEST_BACKTEST_REPORT.write_text(report, encoding="utf-8")
    append_results(results, config.RESULTS_CSV, config.TEST_START, config.TEST_END)
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))
    code = run_script("final_report")
    if code:
        raise RuntimeError(f"final_report failed (exit code {code}).")
    return results


def main(argv: list[str] | None = None, pipeline=None, regressor=None) -> int:
    set_seeds()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run the whole pipeline.")
    parser.add_argument("--skip-tuning", action="store_true", help="reuse the 2015 results")
    parser.add_argument("--no-chronos", action="store_true", help="leave out Chronos-2")
    parser.add_argument("--rpt", action="store_true", help="also RPT-1 (needs a GPU and HF access)")
    parser.add_argument("--final-only", action="store_true",
                        help="only the final 2016 step (data, EDA and 2015 results already there)")
    args = parser.parse_args(argv)

    steps = [] if args.final_only else list(PREPARATION)
    if not (args.skip_tuning or args.final_only):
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
