"""Run the exploratory data analysis on the prepared hourly data.

Spec: openspec/specs/exploratory-analysis/spec.md

Reads   data/processed/jena_hourly.parquet   (run scripts/prepare_data.py first)
Writes  reports/figures/*.png
        reports/eda_summary.md
        reports/eda_covariate_correlation.csv

Only the training period (2009-2014) is used.

Usage:
    python scripts/run_eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.seeds import set_seeds  # noqa: E402
from jena_forecast.eda import build_summary, compute_stats, make_figures, select_eda_data  # noqa: E402


def main() -> int:
    set_seeds()
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1

    df = select_eda_data(pd.read_parquet(config.HOURLY_DATA_PATH))
    print(f"EDA on the training period: {len(df):,} hours")

    stats = compute_stats(df)
    figures = make_figures(df, stats, config.FIGURES_DIR)
    for path in figures:
        print(f"Wrote {path}")

    stats.covariate_table.to_csv(config.EDA_COVARIATE_TABLE_PATH)
    print(f"Wrote {config.EDA_COVARIATE_TABLE_PATH}")
    config.EDA_SUMMARY_PATH.write_text(build_summary(stats, figures), encoding="utf-8")
    print(f"Wrote {config.EDA_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
