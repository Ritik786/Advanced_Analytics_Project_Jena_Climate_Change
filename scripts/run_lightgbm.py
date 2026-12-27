"""Backtest the LightGBM benchmark on the 2015 validation period.

One direct LightGBM regressor per horizon, trained on the 2009-2014 feature tables
(feature-engineering spec), seed config.SEED. The number of trees is chosen by early
stopping on the held-out window config.LGBM_STOPPING_FOR_VAL (Jul-Dec 2014), then each
model is refit on all of 2009-2014 with that number of trees, so 2015 plays no part in
fitting. Origins every hour, like the baseline run; Naive and seasonal naive are run on
the same origins for comparison. The test year is never used here.

Reads   data/processed/jena_hourly.parquet
Writes  reports/results.csv                (rows are added/updated)
        reports/results/lightgbm_val.csv
        reports/lightgbm_val.md
        reports/forecasts/*_step1_*.parquet  (forecasts per model, for the dashboard)

Usage:
    python scripts/run_lightgbm.py
"""

from __future__ import annotations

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
from jena_forecast.foundation import LightGBMDirect  # noqa: E402


def model_summary(model: LightGBMDirect) -> pd.DataFrame:
    """Trees chosen by early stopping and the five most important features per horizon."""
    rows = []
    for h, m in model.models.items():
        gain = pd.Series(m.booster_.feature_importance("gain"), index=model.feature_names_[h])
        top = (gain / gain.sum()).nlargest(5)
        rows.append({
            "horizon": h,
            "trees (early stopping)": model.best_iteration_[h],
            "features": len(model.feature_names_[h]),
            "top features (share of gain)": ", ".join(f"{k} {v:.0%}" for k, v in top.items()),
        })
    return pd.DataFrame(rows)


def main() -> int:
    set_seeds()
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1

    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    stop_start, stop_end = config.LGBM_STOPPING_FOR_VAL
    lgbm = LightGBMDirect(hourly.loc[stop_start:stop_end])
    t0 = time.time()
    results, forecasts = backtest([Naive(), SeasonalNaive(), lgbm], hourly, config.VAL_START, config.VAL_END)
    save_forecasts(forecasts, config.VAL_START, config.VAL_END, 1)
    results = flag_leakage(results)
    print(f"Backtest took {time.time() - t0:.0f} s; origins every hour.\n")

    summary = model_summary(lgbm)
    print(summary.to_string(index=False))
    print()
    print(results.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.LGBM_VAL_CSV, index=False)
    report = results_markdown(results, config.VAL_START, config.VAL_END).replace(
        "# Backtest results", "# LightGBM benchmark (2015)", 1
    )
    report += "\n".join([
        "",
        "## Model",
        "",
        "One direct regressor per horizon. The number of trees is chosen by early stopping "
        f"on the held-out window {stop_start:%Y-%m-%d} to {stop_end:%Y-%m-%d} "
        f"(patience {config.LGBM_EARLY_STOPPING_ROUNDS} trees), then each model is refit on "
        f"all of the training period with that number of trees; seed {config.SEED}. "
        "2015 is not used for fitting or for choosing the number of trees.",
        "",
        summary.to_markdown(index=False),
        "",
    ])
    config.LGBM_VAL_REPORT.write_text(report, encoding="utf-8")
    append_results(results, config.RESULTS_CSV, config.VAL_START, config.VAL_END)
    print(f"\nUpdated {config.RESULTS_CSV}; wrote {config.LGBM_VAL_CSV} and {config.LGBM_VAL_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
