"""Leakage audit on the real data: do forecasts change when the future changes?

For every model in reports/results.csv, the 2015 backtest is run twice on a 37-day
window: once on the real data and once with every value after a cut-off shifted by
+25 (temperature and covariates). Models are rebuilt from each dataset, including
data they get at construction (LightGBM's early-stopping window). Any forecast made at
or before the cut-off that changes has seen data from after its origin.

Writes  reports/leakage_audit.md

Usage:
    python scripts/leakage_audit.py            # all models (Chronos-2 is slow on CPU)
    python scripts/leakage_audit.py --no-chronos
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.backtest import future_perturbation_audit  # noqa: E402
from jena_forecast.baselines import all_baselines  # noqa: E402
from jena_forecast.foundation import LightGBMDirect, chronos_grid  # noqa: E402

START = config.VAL_START
END = config.VAL_START + pd.Timedelta(days=30) - pd.Timedelta(hours=1)
CUT = config.VAL_START + pd.Timedelta(days=15)
REPORT = config.REPORTS_DIR / "leakage_audit.md"


def run(include_chronos: bool = True) -> pd.DataFrame:
    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    parts = []

    def hourly_models(data):
        return [*all_baselines(), LightGBMDirect(data.loc[slice(*config.LGBM_STOPPING_FOR_VAL)])]

    t0 = time.time()
    parts.append(future_perturbation_audit(hourly_models, hourly, START, END, CUT).assign(origin_step=1))
    print(f"baselines + LightGBM: {time.time() - t0:.0f} s", flush=True)
    if include_chronos:
        t0 = time.time()
        parts.append(future_perturbation_audit(lambda d: chronos_grid(), hourly, START, END, CUT,
                                               origin_step=72).assign(origin_step=72))
        print(f"Chronos-2: {time.time() - t0:.0f} s", flush=True)
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-chronos", action="store_true")
    args = parser.parse_args()
    if not config.HOURLY_DATA_PATH.exists():
        print(f"Missing {config.HOURLY_DATA_PATH}. Run: python scripts/prepare_data.py")
        return 1
    out = run(include_chronos=not args.no_chronos)
    print(out.to_string(index=False))
    REPORT.write_text("\n".join([
        "# Leakage audit (future perturbation)",
        "",
        f"Backtest window {START} to {END}; every value after {CUT} shifted by +25 and the "
        "models rebuilt. Forecasts made at origins up to the cut-off are compared; a model "
        "passes if none of them changes (tolerance 1e-9).",
        "",
        out.to_markdown(index=False, floatfmt=".3g"),
        "",
    ]), encoding="utf-8")
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
