"""Prepare the hourly dataset and the data-quality report from the raw CSV.

Reads   data/raw/jena_climate_2009_2016.csv   (run scripts/download_data.py first)
Writes  data/processed/jena_hourly.parquet
        reports/data_quality.md

Usage:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jena_forecast import config  # noqa: E402
from jena_forecast.seeds import set_seeds  # noqa: E402
from jena_forecast.data import load_raw, prepare, validate_hourly  # noqa: E402
from jena_forecast.quality import build_report  # noqa: E402


def main() -> int:
    set_seeds()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not config.RAW_CSV_PATH.exists():
        print(f"Missing {config.RAW_CSV_PATH}. Run: python scripts/download_data.py")
        return 1

    print(f"Reading {config.RAW_CSV_PATH} ...")
    result = prepare(load_raw(config.RAW_CSV_PATH))

    config.HOURLY_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.hourly.to_parquet(config.HOURLY_DATA_PATH)
    print(f"Wrote {config.HOURLY_DATA_PATH} ({len(result.hourly):,} hourly rows)")

    config.DATA_QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DATA_QUALITY_REPORT_PATH.write_text(build_report(result), encoding="utf-8")
    print(f"Wrote {config.DATA_QUALITY_REPORT_PATH}")

    problems = validate_hourly(result.hourly)
    if problems:
        print("Validation FAILED: " + "; ".join(problems))
        return 1
    print("Validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
