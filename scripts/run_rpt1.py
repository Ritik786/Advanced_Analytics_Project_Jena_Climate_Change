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
    python scripts/run_rpt1.py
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
    results_markdown,
)
from jena_forecast.baselines import Naive, SeasonalNaive  # noqa: E402
from jena_forecast.foundation import RPT1Direct  # noqa: E402


def main(regressor=None) -> int:
    set_seeds()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1

    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    models = [Naive(), SeasonalNaive(), RPT1Direct(regressor=regressor)]
    t0 = time.time()
    results, forecasts = backtest(
        models, hourly, config.VAL_START, config.VAL_END, origin_step=config.TUNING_ORIGIN_STEP
    )
    rpt_file = save_forecasts(forecasts, config.VAL_START, config.VAL_END, config.TUNING_ORIGIN_STEP)[-1]
    results = flag_leakage(results)
    print(f"Backtest took {time.time() - t0:.0f} s; origins every {config.TUNING_ORIGIN_STEP} h; "
          f"context {config.RPT_CONTEXT_SIZE} rows.\n")
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))

    config.RPT_RESULTS_CSV.unlink(missing_ok=True)  # this file holds only this run
    append_results(results, config.RPT_RESULTS_CSV, config.VAL_START, config.VAL_END)
    report = results_markdown(results, config.VAL_START, config.VAL_END).replace(
        "# Backtest results", "# SAP RPT-1-OSS (2015)", 1
    )
    report += (
        f"\nIn-context rows: the {config.RPT_CONTEXT_SIZE} most recent feature-table rows whose "
        "target time is at or before the origin; same feature columns as LightGBM.\n"
    )
    config.RPT_VAL_REPORT.write_text(report, encoding="utf-8")
    print(f"\nWrote {config.RPT_RESULTS_CSV}, {config.RPT_VAL_REPORT} and {rpt_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
