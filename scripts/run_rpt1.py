"""Backtest SAP RPT-1-OSS on the 2015 validation period (meant for a GPU, e.g. Colab).

One direct prediction per horizon (1, 24, 168 h) from the shared feature tables;
the in-context rows are the config.RPT_CONTEXT_SIZE most recent rows whose target
is known at the origin. Origins every config.TUNING_ORIGIN_STEP hours; Naive and
seasonal naive run on the same origins for comparison and the leakage check. The
test year is never used here.

Needs a Hugging Face login with access to the gated SAP/sap-rpt-1-oss checkpoint.

Reads   data/processed/jena_hourly.parquet
Writes  reports/results_rpt1.csv   (same columns as reports/results.csv)
        reports/forecasts/<period>_step168_RPT-1.parquet   (for the dashboard)
        reports/rpt1_val.md

Usage:
    python scripts/run_rpt1.py           # 2015, origins every 168 h
    python scripts/run_rpt1.py --final   # 2016 test run, origins every 24 h at 00:00
                                         # (writes reports/results_rpt1_final.csv,
                                         # reports/rpt1_final.md, the forecast file and
                                         # reports/results/example_week_paths_rpt1.parquet)
"""

from __future__ import annotations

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
    save_forecasts,
    backtest,
    flag_leakage,
    forecast_path,
    results_markdown,
)
from jena_forecast.baselines import Naive, SeasonalNaive  # noqa: E402
from jena_forecast.foundation import RPT1Direct  # noqa: E402


def main(regressor=None, final: bool = False) -> int:
    """2015 validation run, or with `final` the 2016 test run (origins every
    config.FINAL_ORIGIN_STEP hours at 00:00, the same origins as scripts/run_all.py)."""
    set_seeds()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1
    if final:
        start, end, step = config.TEST_START, config.TEST_END, config.FINAL_ORIGIN_STEP
        csv, report_path, title = config.RPT_FINAL_RESULTS_CSV, config.RPT_FINAL_REPORT, "SAP RPT-1-OSS (2016)"
    else:
        start, end, step = config.VAL_START, config.VAL_END, config.TUNING_ORIGIN_STEP
        csv, report_path, title = config.RPT_RESULTS_CSV, config.RPT_VAL_REPORT, "SAP RPT-1-OSS (2015)"

    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    models = [Naive(), SeasonalNaive(), RPT1Direct(regressor=regressor)]
    t0 = time.time()
    results, forecasts = backtest(models, hourly, start, end, allow_test=final, origin_step=step)
    rpt_file = save_forecasts(forecasts, start, end, step)[-1]
    results = flag_leakage(results)
    print(f"Backtest took {time.time() - t0:.0f} s; origins every {step} h; "
          f"context {config.RPT_CONTEXT_SIZE} rows.\n")
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))

    csv.unlink(missing_ok=True)  # this file holds only this run
    append_results(results, csv, start, end)
    written = [csv, report_path, rpt_file]
    if final:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        forecast_path(models[-1], hourly, config.FINAL_EXAMPLE_ORIGIN).to_parquet(
            config.RPT_EXAMPLE_WEEK_PATHS, index=False)
        written.append(config.RPT_EXAMPLE_WEEK_PATHS)
    report = results_markdown(results, start, end).replace("# Backtest results", f"# {title}", 1)
    report += (
        f"\nIn-context rows: the {config.RPT_CONTEXT_SIZE} most recent feature-table rows whose "
        "target time is at or before the origin; same feature columns as LightGBM.\n"
    )
    report_path.write_text(report, encoding="utf-8")
    print("\nWrote " + ", ".join(map(str, written)))
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Backtest RPT-1 (GPU).")
    parser.add_argument("--final", action="store_true", help="the 2016 test run instead of 2015")
    raise SystemExit(main(final=parser.parse_args().final))
