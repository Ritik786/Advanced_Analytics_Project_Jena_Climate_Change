"""Results dashboard (spec: openspec/specs/dashboard/spec.md).

Reads only saved results: reports/results.csv (plus reports/results_rpt1.csv from the
Colab run, if present) and the forecast files in reports/forecasts/ written by the
backtest scripts. It never fits or runs a model, and imports nothing that could.
Models without saved results (e.g. RPT-1 before its Colab run) are simply absent.

Run:
    streamlit run src/jena_forecast/dashboard.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from jena_forecast import config

RESULT_KEYS = ["model", "horizon", "period_start", "period_end", "origin_step"]
METRICS = ["rmse", "mae", "mase"]
MAX_PLOTTED = 4  # at most four forecast lines in the plot, so each stays readable
WEEK = pd.Timedelta(days=7)
HOUR = pd.Timedelta(hours=1)

# Fixed colour per model family (reference palette slots 1-8, light mode), so a model
# keeps its colour whatever else is selected. Variants within a family get line styles.
FAMILY_COLOURS = {
    "Naive": "#257de0",
    "SeasonalNaive": "#f47230",
    "SES": "#00b894",
    "Holt": "#f2a600",
    "HoltWinters": "#ee7fac",
    "LightGBM": "#008a17",
    "Chronos2": "#6a4ce2",
    "RPT-1": "#ec4647",
}
OTHER_COLOUR = "#666666"
ACTUAL_COLOUR = "#191919"
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
BEST_CELL = "background-color: #cce3fd; font-weight: 600"


# --- Loading (saved files only) ----------------------------------------------
def load_results(paths: list[Path] | None = None) -> pd.DataFrame:
    """All saved metric rows. Files that do not exist are skipped; a row present in
    several files is taken from the first (reports/results.csv)."""
    if paths is None:
        paths = [config.RESULTS_CSV, config.RPT_RESULTS_CSV]
    parts = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not parts:
        return pd.DataFrame(columns=[*RESULT_KEYS, "n_origins", *METRICS, "coverage", "flag"])
    out = pd.concat(parts, ignore_index=True)
    for c in ("period_start", "period_end"):
        out[c] = pd.to_datetime(out[c])
    if "origin_step" not in out:
        out["origin_step"] = 1
    out["origin_step"] = out["origin_step"].fillna(1).astype(int)
    out["horizon"] = out["horizon"].astype(int)
    return out.drop_duplicates(RESULT_KEYS, keep="first").reset_index(drop=True)


def load_forecasts(directory: Path | None = None) -> pd.DataFrame:
    """All saved forecast files (one per model, period and origin step)."""
    files = forecast_files(directory)
    if not files:
        return pd.DataFrame(columns=[
            "model", "period_start", "period_end", "origin_step",
            "origin", "target", "horizon", "forecast", "q10", "q90", "actual",
        ])
    out = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    out["origin_step"] = out["origin_step"].astype(int)
    out["horizon"] = out["horizon"].astype(int)
    return out


def forecast_files(directory: Path | None = None) -> list[Path]:
    directory = config.FORECASTS_DIR if directory is None else Path(directory)
    return sorted(directory.glob("*.parquet")) if directory.exists() else []


def file_stamps(paths: list[Path]) -> tuple:
    """(path, modification time, size) per file, None for a missing file: the cache key,
    so a new or updated results file (e.g. from the RPT-1 Colab run) is picked up."""
    out = []
    for p in map(Path, paths):
        s = p.stat() if p.exists() else None
        out.append((str(p), s and s.st_mtime_ns, s and s.st_size))
    return tuple(out)


def _cached_results(st, stamps: tuple) -> pd.DataFrame:
    return st.cache_data(_load_results_for, show_spinner=False)(stamps)


def _cached_forecasts(st, directory: str, stamps: tuple) -> pd.DataFrame:
    return st.cache_data(_load_forecasts_for, show_spinner=False)(directory, stamps)


def _load_results_for(stamps: tuple) -> pd.DataFrame:
    return load_results([Path(s[0]) for s in stamps])


def _load_forecasts_for(directory: str, stamps: tuple) -> pd.DataFrame:
    return load_forecasts(Path(directory))


# --- Selection helpers ---------------------------------------------------------
def periods(results: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Evaluation periods with results, latest first (2016 once the final run exists)."""
    pairs = results[["period_start", "period_end"]].drop_duplicates()
    pairs = pairs.sort_values("period_start", ascending=False)
    return list(pairs.itertuples(index=False, name=None))


def period_label(period: tuple[pd.Timestamp, pd.Timestamp]) -> str:
    start, end = period
    tag = " (test)" if start >= config.TEST_START else " (tuning)" if start >= config.VAL_START else ""
    return f"{start:%Y-%m-%d} to {end:%Y-%m-%d}{tag}"


def in_period(df: pd.DataFrame, period, step: int | None = None) -> pd.DataFrame:
    mask = (df["period_start"] == period[0]) & (df["period_end"] == period[1])
    if step is not None:
        mask &= df["origin_step"] == step
    return df[mask]


def origin_steps(results: pd.DataFrame, period) -> list[int]:
    """Origin steps of a period, the one with the most models first."""
    rows = in_period(results, period)
    counts = rows.groupby("origin_step")["model"].nunique()
    return sorted(counts.index, key=lambda s: (-counts[s], s))


def models_for(results: pd.DataFrame, period, step: int) -> list[str]:
    return sorted(in_period(results, period, step)["model"].unique(), key=model_sort_key)


def model_family(name: str) -> str:
    """Family of a model name: Chronos2+cov(ctx=512) -> Chronos2, Holt(damped) -> Holt."""
    return re.split(r"[(+]", name, maxsplit=1)[0]


def model_sort_key(name: str):
    families = list(FAMILY_COLOURS)
    fam = model_family(name)
    return (families.index(fam) if fam in families else len(families), name)


def model_style(name: str, all_models: list[str]) -> tuple[str, str]:
    """(colour, dash) of a model: colour from its family, dash from its position among
    that family's models in `all_models` (all models of the period, not the selection)."""
    fam = model_family(name)
    siblings = sorted({m for m in all_models if model_family(m) == fam} | {name})
    dash = DASHES[siblings.index(name) % len(DASHES)]
    return FAMILY_COLOURS.get(fam, OTHER_COLOUR), dash


def default_models(models: list[str], results: pd.DataFrame, period, step: int, horizon: int) -> list[str]:
    """Naive plus the best (lowest RMSE) model of up to three other families."""
    table = error_table(results, models, horizon, period, step)
    picks = [m for m in ("Naive",) if m in models]
    seen = {model_family(m) for m in picks}
    for m in table["model"]:
        if len(picks) >= MAX_PLOTTED:
            break
        if model_family(m) not in seen:
            picks.append(m)
            seen.add(model_family(m))
    return picks


# --- Error table ----------------------------------------------------------------
def error_table(results: pd.DataFrame, models: list[str], horizon: int, period, step: int) -> pd.DataFrame:
    """RMSE, MAE and MASE of the selected models at one horizon, best RMSE first."""
    rows = in_period(results, period, step)
    rows = rows[rows["model"].isin(models) & (rows["horizon"] == horizon)]
    cols = ["model", "n_origins", *METRICS, "coverage", "flag"]
    out = rows.reindex(columns=cols).sort_values(["rmse", "model"]).reset_index(drop=True)
    out["flag"] = out["flag"].astype(object).where(out["flag"].notna(), "")
    return out


def highlight_best(table: pd.DataFrame) -> pd.DataFrame:
    """CSS per cell: the best (lowest) RMSE, MAE and MASE are highlighted."""
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    for c in METRICS:
        if table[c].notna().any():
            css.loc[table[c] == table[c].min(), c] = BEST_CELL
    return css


def styled_table(table: pd.DataFrame):
    shown = table.rename(columns={"n_origins": "origins", "rmse": "RMSE", "mae": "MAE",
                                  "mase": "MASE", "coverage": "q10-q90 coverage"})
    css = highlight_best(table).set_axis(shown.columns, axis=1)
    return (shown.style.apply(lambda _: css, axis=None)
            .format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "MASE": "{:.3f}",
                     "q10-q90 coverage": "{:.1%}"}, na_rep="-"))


# --- Actual vs forecast -----------------------------------------------------------
def weeks(period) -> list[pd.Timestamp]:
    """Start of each 7-day block of the period (the last one may be shorter)."""
    start, end = period
    return list(pd.date_range(start, end, freq=WEEK))


def week_label(week_start: pd.Timestamp, period) -> str:
    week_end = min(week_start + WEEK - HOUR, period[1])
    n = (week_start - period[0]) // WEEK + 1
    return f"Week {n}: {week_start:%d %b} to {week_end:%d %b %Y}"


def actual_series(forecasts: pd.DataFrame, period, week_start: pd.Timestamp) -> pd.Series:
    """Observed temperature in the week, from the `actual` column of every saved file of
    the period (all models, steps and horizons), so no data file is read."""
    rows = in_period(forecasts, period)
    rows = rows[(rows["target"] >= week_start) & (rows["target"] < week_start + WEEK)]
    return rows.groupby("target")["actual"].first().sort_index()


def week_forecasts(forecasts: pd.DataFrame, models: list[str], horizon: int, period, step: int,
                   week_start: pd.Timestamp) -> pd.DataFrame:
    rows = in_period(forecasts, period, step)
    mask = (rows["model"].isin(models) & (rows["horizon"] == horizon)
            & (rows["target"] >= week_start) & (rows["target"] < week_start + WEEK))
    return rows[mask].sort_values(["model", "target"])


def forecast_figure(actual: pd.Series, fc: pd.DataFrame, models: list[str], all_models: list[str],
                    horizon: int, step: int) -> go.Figure:
    """Actual temperature and each model's forecast for the week.

    With hourly origins (step 1) every hour of the week has a forecast: lines, with the
    q10-q90 band as a shaded area. With sparser origins there are only a few forecasts
    a week at a given horizon: markers, with the band as error bars.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual.index, y=actual.to_numpy(), name="Actual", mode="lines",
        line=dict(color=ACTUAL_COLOUR, width=2),
        hovertemplate="%{x|%d %b %H:%M}<br>Actual %{y:.1f} °C<extra></extra>",
    ))
    dense = step == 1
    for name in models:
        part = fc[fc["model"] == name]
        if part.empty:
            continue
        colour, dash = model_style(name, all_models)
        has_band = part["q10"].notna().all() and part["q90"].notna().all()
        if has_band and dense:
            fig.add_trace(go.Scatter(
                x=np.concatenate([part["target"], part["target"][::-1]]),
                y=np.concatenate([part["q90"], part["q10"][::-1]]),
                fill="toself", fillcolor=_rgba(colour, 0.18), line=dict(width=0),
                name=f"{name} q10-q90", legendgroup=name, hoverinfo="skip", showlegend=True,
            ))
        error_y = None
        if has_band and not dense:
            error_y = dict(type="data", symmetric=False, color=colour, thickness=2, width=6,
                           array=(part["q90"] - part["forecast"]).to_numpy(),
                           arrayminus=(part["forecast"] - part["q10"]).to_numpy())
        fig.add_trace(go.Scatter(
            x=part["target"], y=part["forecast"], name=name, legendgroup=name,
            mode="lines" if dense else "markers",
            line=dict(color=colour, width=2, dash=dash),
            marker=dict(color=colour, size=10, line=dict(color="#ffffff", width=2)),
            error_y=error_y,
            customdata=np.stack([part["origin"].dt.strftime("%d %b %H:%M"),
                                 part["q10"].to_numpy(), part["q90"].to_numpy()], axis=-1),
            hovertemplate=(f"{name}<br>%{{x|%d %b %H:%M}}: %{{y:.1f}} °C"
                           "<br>from origin %{customdata[0]}"
                           + ("<br>q10-q90 %{customdata[1]:.1f} to %{customdata[2]:.1f} °C" if has_band else "")
                           + "<extra></extra>"),
        ))
    fig.update_layout(
        height=430, margin=dict(l=10, r=10, t=30, b=10), hovermode="closest",
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(color=ACTUAL_COLOUR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(title="Temperature (°C)", gridcolor=GRID, zeroline=False,
                   tickfont=dict(color=TEXT_SECONDARY)),
        xaxis=dict(gridcolor=GRID, tickfont=dict(color=TEXT_SECONDARY)),
    )
    return fig


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# --- App ----------------------------------------------------------------------------
def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Jena temperature forecasts", layout="wide")
    st.title("Forecasting hourly temperature in Jena")

    result_files = [config.RESULTS_CSV, config.RPT_RESULTS_CSV]
    results = _cached_results(st, file_stamps(result_files))
    forecasts = _cached_forecasts(st, str(config.FORECASTS_DIR), file_stamps(forecast_files()))
    if results.empty:
        st.warning(f"No saved results in {config.RESULTS_CSV}. Run the backtest scripts first.")
        return

    all_periods = periods(results)
    if not any(p[0] >= config.TEST_START for p in all_periods):
        st.caption("Only tuning-period results exist so far; the 2016 test results appear here "
                   "after the final evaluation.")

    c1, c2, c3 = st.columns([2, 1, 1])
    period = c1.selectbox("Evaluation period", all_periods, format_func=period_label)
    steps = origin_steps(results, period)
    step = c2.selectbox("Forecast origins", steps, format_func=lambda s: f"every {s} h")
    horizon = c3.radio("Horizon", config.HORIZONS, horizontal=True, format_func=lambda h: f"{h} h")

    models = models_for(results, period, step)
    chosen = st.multiselect(
        "Models", models,
        default=default_models(models, results, period, step, config.CHRONOS_SELECTION_HORIZON),
        max_selections=MAX_PLOTTED,
        help=f"Up to {MAX_PLOTTED}. Only models with saved results for this period and origin step are listed.",
    )
    if not chosen:
        st.info("Choose at least one model.")
        return

    week_starts = weeks(period)
    week_start = st.select_slider("Week", week_starts, format_func=lambda w: week_label(w, period))

    fc = week_forecasts(forecasts, chosen, horizon, period, step, week_start)
    missing = [m for m in chosen if m not in set(fc["model"])]
    actual = actual_series(forecasts, period, week_start)
    st.subheader(f"Actual vs. {horizon}-hour-ahead forecast")
    if step != 1:
        st.caption(f"Origins every {step} h: each model has about {7 * 24 // step or 1} forecast(s) "
                   "a week at this horizon (markers; bars show q10-q90).")
    st.plotly_chart(forecast_figure(actual, fc, chosen, models, horizon, step), width="stretch")
    if missing:
        st.caption("No saved forecasts this week for: " + ", ".join(missing))

    st.subheader(f"Errors at {horizon} h (°C; MASE scaled by the training seasonal naive)")
    table = error_table(results, chosen, horizon, period, step)
    st.dataframe(styled_table(table), hide_index=True, width="stretch")
    st.caption(f"Sorted by RMSE, best first; best values highlighted. "
               f"Scored on {int(table['n_origins'].max())} origins per model.")


if __name__ == "__main__":
    main()
