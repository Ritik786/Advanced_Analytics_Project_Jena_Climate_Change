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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.seeds import set_seeds  # noqa: E402
from jena_forecast.backtest import future_perturbation_audit  # noqa: E402
from jena_forecast.baselines import all_baselines  # noqa: E402
from jena_forecast.foundation import LightGBMDirect, RPT1Direct, chronos_grid  # noqa: E402

START = config.VAL_START
END = config.VAL_START + pd.Timedelta(days=30) - pd.Timedelta(hours=1)
CUT = config.VAL_START + pd.Timedelta(days=15)
REPORT = config.REPORTS_DIR / "leakage_audit.md"
# RPT-1 runs only on a GPU (Colab). Its pipeline is audited with a stand-in regressor whose
# output depends on every value it is given, over all of 2015 at the RPT-1 origin step.
RPT_START, RPT_END = config.VAL_START, config.VAL_END
RPT_CUT = config.VAL_START + pd.Timedelta(days=182)
RPT_NAME = "RPT-1 (inputs to the regressor)"


class InputDigest:
    """Stand-in for SAP_RPT_OSS_Regressor: each prediction is a weighted sum of every
    context value, context target and query value, so any change in what the model is
    given changes the prediction."""

    def fit(self, X, y):
        w = np.arange(1, X.shape[1] + 1)
        self._digest = float((X.to_numpy() * w).sum() + 3.0 * np.asarray(y).sum())
        return self

    def predict(self, X):
        w = np.arange(1, X.shape[1] + 1)
        return self._digest * 1e-9 + (X.to_numpy() * w).sum(axis=1)


def rpt_pipeline_audit(hourly: pd.DataFrame) -> pd.DataFrame:
    def models(_):
        rpt = RPT1Direct(regressor=InputDigest())
        rpt.name = RPT_NAME
        return [rpt]

    return future_perturbation_audit(models, hourly, RPT_START, RPT_END, RPT_CUT,
                                     origin_step=config.TUNING_ORIGIN_STEP, tolerance=0.0)


def run(include_chronos: bool = True) -> pd.DataFrame:
    hourly = pd.read_parquet(config.HOURLY_DATA_PATH)
    parts = []

    def hourly_models(data):
        return [*all_baselines(), LightGBMDirect(data.loc[slice(*config.LGBM_STOPPING_FOR_VAL)])]

    t0 = time.time()
    parts.append(future_perturbation_audit(hourly_models, hourly, START, END, CUT).assign(origin_step=1))
    print(f"baselines + LightGBM: {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    parts.append(rpt_pipeline_audit(hourly).assign(origin_step=config.TUNING_ORIGIN_STEP))
    print(f"RPT-1 pipeline: {time.time() - t0:.0f} s", flush=True)
    if include_chronos:
        t0 = time.time()
        parts.append(future_perturbation_audit(lambda d: chronos_grid(), hourly, START, END, CUT,
                                               origin_step=72).assign(origin_step=72))
        print(f"Chronos-2: {time.time() - t0:.0f} s", flush=True)
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    set_seeds()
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
        f"RPT-1 needs a GPU, so its row audits what the model is given: the real RPT-1 "
        f"pipeline (context of {config.RPT_CONTEXT_SIZE} rows, query row) on {RPT_START:%Y-%m-%d} "
        f"to {RPT_END:%Y-%m-%d}, cut-off {RPT_CUT:%Y-%m-%d}, origins every "
        f"{config.TUNING_ORIGIN_STEP} h, with a stand-in regressor whose output depends on every "
        "value it receives (tolerance 0). The model cannot see anything else.",
        "",
        out.to_markdown(index=False, floatfmt=".3g"),
        "",
    ]), encoding="utf-8")
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
