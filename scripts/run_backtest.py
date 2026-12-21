"""Backtest the models on the 2015 validation period.

Reads   data/processed/jena_hourly.parquet
Writes  reports/results/backtest_val.csv   (MAE per model and horizon)
        reports/backtest_val.md

The test year is never used here.

Usage:
    python scripts/run_backtest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.backtest import backtest, results_markdown  # noqa: E402
from jena_forecast.models import SeasonalNaive  # noqa: E402


def main() -> int:
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1

    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    models = [SeasonalNaive()]
    results, _ = backtest(models, hourly, config.VAL_START, config.VAL_END)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.VAL_BACKTEST_CSV, index=False)
    config.VAL_BACKTEST_REPORT.write_text(
        results_markdown(results, config.VAL_START, config.VAL_END), encoding="utf-8"
    )
    print(results.to_string(index=False))
    print(f"Wrote {config.VAL_BACKTEST_CSV} and {config.VAL_BACKTEST_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
