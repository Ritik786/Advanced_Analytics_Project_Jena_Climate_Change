"""Backtest the baseline models on the 2015 validation period.

Reads   data/processed/jena_hourly.parquet
Writes  reports/results.csv                  (shared results file; rows are added/updated)
        reports/results/backtest_val.csv     (this run: RMSE, MAE, MASE, coverage per model and horizon)
        reports/backtest_val.md
        reports/forecasts/*_step1_*.parquet  (forecasts per model, for the dashboard)

Exponential smoothing parameters are estimated once on 2009-2014 and stay fixed
during the backtest. The test year is never used here.

Usage:
    python scripts/run_backtest.py
"""

from __future__ import annotations

import sys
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
from jena_forecast.baselines import _ExpSmoothing, all_baselines  # noqa: E402


def parameter_table(models) -> pd.DataFrame:
    """Fitted smoothing parameters of the exponential smoothing models."""
    rows = []
    for m in models:
        if isinstance(m, _ExpSmoothing):
            rows.append({"model": m.name, "alpha": m.alpha, "beta": m.beta,
                         "gamma": m.gamma, "phi": m.params.get("phi")})
    return pd.DataFrame(rows)


def main() -> int:
    set_seeds()
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1

    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    models = all_baselines()
    results, forecasts = backtest(models, hourly, config.VAL_START, config.VAL_END)
    save_forecasts(forecasts, config.VAL_START, config.VAL_END, 1)
    results = flag_leakage(results)  # warns about any model far better than Naive

    params = parameter_table(models)
    print("Fitted parameters (estimated once on the training period, fixed in the backtest):")
    print(params.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.5f}"))
    print()
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.VAL_BACKTEST_CSV, index=False)
    config.VAL_BACKTEST_REPORT.write_text(
        results_markdown(results, config.VAL_START, config.VAL_END), encoding="utf-8"
    )
    append_results(results, config.RESULTS_CSV, config.VAL_START, config.VAL_END)
    print(f"\nUpdated {config.RESULTS_CSV}; wrote {config.VAL_BACKTEST_CSV} and "
          f"{config.VAL_BACKTEST_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
