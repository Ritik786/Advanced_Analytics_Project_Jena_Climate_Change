"""Final 2016 report from saved results only (spec: evaluation, "Final evaluation report").

No model is fitted or run here. Reads the 2016 rows of reports/results.csv (written by
scripts/run_all.py), reports/results_rpt1_final.csv from the Colab run if present
(merged into results.csv first), the 2016 forecast files and the example-week paths.

Writes  reports/results_final.csv            2016 results of all models, with the leakage flag
        reports/results/dm_tests.csv         Diebold-Mariano tests (config.DM_*)
        reports/figures/results_by_horizon.png
        reports/figures/example_week.png
        reports/final_report.md

Usage:
    python scripts/final_report.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.seeds import set_seeds  # noqa: E402
from jena_forecast.backtest import (  # noqa: E402
    LEAKAGE_FLAG,
    append_results,
    flag_leakage,
)
from jena_forecast.dashboard import FAMILY_COLOURS, model_family, model_sort_key  # noqa: E402
from jena_forecast.foundation import Chronos2  # noqa: E402
from jena_forecast.stats import dm_table  # noqa: E402

INK, INK_2, GRID, BAR = "#191919", "#666666", "#e6e6e6", "#257de0"
TABLE_COLUMNS = ["model", "horizon", "n_origins", "rmse", "mae", "mase", "coverage", "flag"]


def primary_chronos() -> str:
    variant = config.CHRONOS_FINAL_PRIMARY
    return Chronos2(config.CHRONOS_FINAL_CONTEXT[variant], use_covariates=variant == "with covariates").name


def merge_rpt1() -> bool:
    """Add the Colab 2016 RPT-1 results to results.csv (rows of the same model, horizon,
    period and origin step are replaced). True if the file was there."""
    path = config.RPT_FINAL_RESULTS_CSV
    if not path.exists():
        return False
    rpt = pd.read_csv(path).drop(columns=["period_start", "period_end", "run_date", "flag"], errors="ignore")
    append_results(rpt, config.RESULTS_CSV, config.TEST_START, config.TEST_END)
    return True


def final_results() -> pd.DataFrame:
    """2016 rows at the final origin step, leakage rule recomputed (warnings printed)."""
    r = pd.read_csv(config.RESULTS_CSV)
    r = r[(pd.to_datetime(r["period_start"]) == config.TEST_START)
          & (pd.to_datetime(r["period_end"]) == config.TEST_END)
          & (r["origin_step"] == config.FINAL_ORIGIN_STEP)]
    if r.empty:
        raise ValueError("No 2016 results in results.csv; run scripts/run_all.py --final-only first.")
    r = flag_leakage(r.drop(columns="flag", errors="ignore"), warn=True)
    return r.sort_values(["horizon", "rmse"])[TABLE_COLUMNS].reset_index(drop=True)


def final_forecasts() -> pd.DataFrame:
    files = sorted(config.FORECASTS_DIR.glob(
        f"{config.TEST_START:%Y%m%d}-{config.TEST_END:%Y%m%d}_step{config.FINAL_ORIGIN_STEP}_*.parquet"))
    if not files:
        raise ValueError("No 2016 forecast files in reports/forecasts/.")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def dm_tests(forecasts: pd.DataFrame) -> pd.DataFrame:
    return dm_table(forecasts, primary_chronos(), config.DM_VERSUS, config.DM_HORIZONS,
                    config.FINAL_ORIGIN_STEP, config.DM_LOSS)


def results_by_horizon_figure(table: pd.DataFrame, path: Path) -> None:
    """MAE per model, one panel per horizon (each with its own scale: errors grow with h)."""
    models = sorted(table["model"].unique(), key=model_sort_key)
    fig, axes = plt.subplots(1, len(config.HORIZONS), figsize=(13, 0.45 * len(models) + 1.8), sharey=True)
    for ax, h in zip(axes, config.HORIZONS):
        part = table[table["horizon"] == h].set_index("model").reindex(models)
        y = np.arange(len(models))
        ax.barh(y, part["mae"], height=0.6, color=BAR)
        for yi, v in zip(y, part["mae"]):
            if np.isfinite(v):
                ax.text(v, yi, f" {v:.2f}", va="center", ha="left", fontsize=9, color=INK)
        ax.set_title(f"{h} h ahead", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("MAE (°C)", color=INK_2)
        ax.set_xlim(0, np.nanmax(part["mae"]) * 1.22)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].set_yticks(np.arange(len(models)), models, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle(f"2016 test year: MAE by horizon (origins every {config.FINAL_ORIGIN_STEP} h at 00:00, "
                 "lower is better)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def example_week_figure(paths: pd.DataFrame, path: Path) -> None:
    """Actual temperature and forecasts from config.FINAL_EXAMPLE_ORIGIN for 168 hours."""
    show = ["Naive", "HoltWinters(m=24)", "LightGBM", primary_chronos(), "RPT-1"]
    origin = pd.Timestamp(paths["origin"].iloc[0])
    actual = paths.drop_duplicates("target").set_index("target")["actual"].sort_index()
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(actual.index, actual.to_numpy(), color=INK, linewidth=2, label="Actual")
    for name in show:
        part = paths[paths["model"] == name].sort_values("target")
        if part.empty:
            continue
        colour = FAMILY_COLOURS.get(model_family(name), INK_2)
        ok = part["forecast"].notna()
        if ok.all():
            ax.plot(part["target"], part["forecast"], color=colour, linewidth=2, label=name)
            if name == primary_chronos() and part["q10"].notna().all():
                ax.fill_between(part["target"], part["q10"], part["q90"], color=colour, alpha=0.18,
                                linewidth=0, label=f"{name} q10-q90")
        else:  # direct model: forecasts at the scored horizons only
            ax.plot(part.loc[ok, "target"], part.loc[ok, "forecast"], "o", color=colour, markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"{name} (1, 24, 168 h)")
    ax.set_ylabel("Temperature (°C)", color=INK_2)
    ax.set_title(f"Forecasts from {origin:%a %d %b %Y %H:%M} for the next 168 hours (2016 test year)",
                 loc="left", color=INK, fontsize=12)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(table: pd.DataFrame, dm: pd.DataFrame, params: pd.DataFrame | None, rpt: bool) -> str:
    flagged = sorted(set(table.loc[table["flag"] == LEAKAGE_FLAG, "model"]))
    lines = [
        "# Final evaluation (2016 test year)",
        "",
        f"Period {config.TEST_START} to {config.TEST_END}; forecast origins every "
        f"{config.FINAL_ORIGIN_STEP} h at 00:00, the same for every model. Settings were frozen "
        "before this run (commit \"chore: freeze final settings before test run\"). Smoothing "
        f"parameters refit on 2009-2015 (fit end {config.ES_FIT_END_FOR_TEST}); LightGBM trained on "
        "2009-2014 with early stopping on 2015; Chronos-2 zero-shot with the context lengths "
        f"chosen on 2015 ({config.CHRONOS_FINAL_CONTEXT}). MASE is scaled by the 2009-2014 seasonal naive.",
        "",
        "## Results",
        "",
        table.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Leakage rule (MAE below 50% of Naive at any horizon)",
        "",
        ("Flagged: " + ", ".join(flagged) + ".") if flagged else "No model is flagged.",
        "",
        f"## Diebold-Mariano tests ({config.DM_LOSS} loss, HLN correction, two-sided)",
        "",
        "Negative statistic: the first model has the lower loss. `lags`: autocovariance lags "
        "used for overlapping forecast windows.",
        "",
        dm.to_markdown(index=False, floatfmt=".4g"),
        "",
    ]
    if params is not None:
        lines += ["## Smoothing parameters (fitted on 2009-2015)", "", params.to_markdown(index=False, floatfmt=".5g"), ""]
    if not rpt:
        lines += ["RPT-1 needs a GPU: its 2016 results come from notebooks/rpt1_colab.ipynb "
                  f"({config.RPT_FINAL_RESULTS_CSV.name}); not added yet.", ""]
    lines += [f"Figures: {config.FIG_RESULTS_BY_HORIZON.name}, {config.FIG_EXAMPLE_WEEK.name}.", ""]
    return "\n".join(lines)


def main() -> int:
    set_seeds()
    rpt = merge_rpt1()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = final_results()
    for w in caught:
        print(f"WARNING {w.message}")
    forecasts = final_forecasts()
    dm = dm_tests(forecasts)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_FINAL_CSV, index=False)
    dm.to_csv(config.DM_TESTS_CSV, index=False)
    paths = pd.read_parquet(config.EXAMPLE_WEEK_PATHS)
    if config.RPT_EXAMPLE_WEEK_PATHS.exists():
        paths = pd.concat([paths, pd.read_parquet(config.RPT_EXAMPLE_WEEK_PATHS)], ignore_index=True)
    results_by_horizon_figure(table, config.FIG_RESULTS_BY_HORIZON)
    example_week_figure(paths, config.FIG_EXAMPLE_WEEK)
    params = pd.read_csv(config.ES_PARAMS_TEST_CSV) if config.ES_PARAMS_TEST_CSV.exists() else None
    config.FINAL_REPORT.write_text(markdown(table, dm, params, rpt), encoding="utf-8")
    print(table.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.3f}"))
    print()
    print(dm.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nWrote {config.RESULTS_FINAL_CSV}, {config.DM_TESTS_CSV}, {config.FIG_RESULTS_BY_HORIZON}, "
          f"{config.FIG_EXAMPLE_WEEK} and {config.FINAL_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
