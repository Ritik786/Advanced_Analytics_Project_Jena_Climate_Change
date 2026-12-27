"""Tune the Chronos-2 context length on the 2015 validation period.

Runs Chronos-2 univariate and with past covariates (humidity, pressure, wind
speed) at every context length in config.CHRONOS_CONTEXT_LENGTHS, plus Naive and
seasonal naive on the same origins for comparison and for the leakage check.
Origins are config.TUNING_ORIGIN_STEP hours apart (hourly origins are too slow
on CPU). The best context length is the one with the lowest RMSE at
config.CHRONOS_SELECTION_HORIZON. The test year is never used here.

Reads   data/processed/jena_hourly.parquet
Writes  reports/results.csv                       (rows are added/updated)
        reports/results/chronos_tuning_val.csv
        reports/chronos_tuning_val.md
        reports/forecasts/*_step168_*.parquet  (forecasts per model, for the dashboard)

Usage:
    python scripts/run_chronos_tuning.py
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
from jena_forecast.foundation import choose_context, chronos_grid  # noqa: E402


def main(pipeline=None) -> int:
    set_seeds()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1

    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    models = [Naive(), SeasonalNaive(), *chronos_grid(pipeline)]
    t0 = time.time()
    results, forecasts = backtest(
        models, hourly, config.VAL_START, config.VAL_END, origin_step=config.TUNING_ORIGIN_STEP
    )
    save_forecasts(forecasts, config.VAL_START, config.VAL_END, config.TUNING_ORIGIN_STEP)
    results = flag_leakage(results)
    print(f"Backtest took {time.time() - t0:.0f} s; origins every {config.TUNING_ORIGIN_STEP} h.\n")
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))

    best, overall = choose_context(results)
    h = config.CHRONOS_SELECTION_HORIZON
    print(f"\nBest context length by {h}-hour RMSE:")
    print(best.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Overall best: {overall}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.CHRONOS_TUNING_CSV, index=False)
    report = results_markdown(results, config.VAL_START, config.VAL_END).replace(
        "# Backtest results", "# Chronos-2 context-length tuning (2015)", 1
    )
    report += "\n".join(
        [
            "",
            f"## Selected context length (lowest {h}-hour RMSE, 2015 only)",
            "",
            best.to_markdown(index=False, floatfmt=".3f"),
            "",
            f"Overall best: **{overall}**.",
            "",
        ]
    )
    config.CHRONOS_TUNING_REPORT.write_text(report, encoding="utf-8")
    append_results(results, config.RESULTS_CSV, config.VAL_START, config.VAL_END)
    print(f"\nUpdated {config.RESULTS_CSV}; wrote {config.CHRONOS_TUNING_CSV} and "
          f"{config.CHRONOS_TUNING_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
