"""Exploratory data analysis of the prepared hourly data.

Statistics are plain functions (tested); `make_figures` draws static PNGs.
EDA feeds modelling decisions, so callers must pass training data only
(see config.EDA_SPLITS); `select_eda_data` enforces that.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from statsmodels.tsa.stattools import acf  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.data import IMPUTED_COLUMN, N_READINGS_COLUMN, SPLIT_COLUMN  # noqa: E402

TARGET = config.TARGET_COLUMN
META_COLUMNS = (SPLIT_COLUMN, N_READINGS_COLUMN, IMPUTED_COLUMN)
SEASONS = {"Winter (DJF)": (12, 1, 2), "Spring (MAM)": (3, 4, 5),
           "Summer (JJA)": (6, 7, 8), "Autumn (SON)": (9, 10, 11)}

# Palette (dataviz reference instance, light mode).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f3a3a3", "#c42b2c"])


# --- Data selection ----------------------------------------------------------
def select_eda_data(hourly: pd.DataFrame, splits=config.EDA_SPLITS) -> pd.DataFrame:
    """Keep only the splits allowed for EDA (training by default).

    Refuses the test split by name and, as a second guard, refuses any row dated
    in the test period even if it was mislabelled.
    """
    if "test" in splits:
        raise ValueError(f"EDA must never use the test split ({config.TEST_START:%Y}).")
    out = hourly[hourly[SPLIT_COLUMN].isin(splits)]
    if (out.index >= config.TEST_START).any():
        raise ValueError(f"EDA data contains rows from the test period ({config.TEST_START:%Y}).")
    return out


def measured_target(df: pd.DataFrame) -> pd.Series:
    """Target with imputed hours set to NaN, so statistics use real measurements only.

    Imputed hours are copies of the value one season earlier and would bias
    seasonal statistics such as the lag-24 autocorrelation.
    """
    y = df[TARGET]
    return y.where(~df[IMPUTED_COLUMN]) if IMPUTED_COLUMN in df else y


def covariate_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (*META_COLUMNS, TARGET)]


# --- Statistics --------------------------------------------------------------
def annual_trend(series: pd.Series) -> tuple[pd.Series, float]:
    """Annual means of complete years and the OLS slope in degrees per decade."""
    years = series.groupby(series.index.year)
    means = years.mean()[years.size() >= config.SEASON_LENGTH * 364]
    slope_per_year = np.polyfit(means.index.to_numpy(float), means.to_numpy(), 1)[0]
    return means, float(slope_per_year * 10)


def daily_profile(series: pd.Series) -> pd.DataFrame:
    """Mean value by hour of day (rows) for each season (columns)."""
    season = pd.Series(index=series.index, dtype="object")
    for name, months in SEASONS.items():
        season[series.index.month.isin(months)] = name
    return series.groupby([series.index.hour, season]).mean().unstack()[list(SEASONS)]


def monthly_means(series: pd.Series) -> pd.Series:
    return series.groupby(series.index.month).mean()


def hour_month_table(series: pd.Series) -> pd.DataFrame:
    """Mean value with hour of day as rows and month as columns."""
    return series.groupby([series.index.hour, series.index.month]).mean().unstack()


def autocorrelation(series: pd.Series, max_lag: int) -> pd.Series:
    values = acf(series.to_numpy(), nlags=max_lag, missing="conservative")
    return pd.Series(values, index=pd.RangeIndex(max_lag + 1, name="lag"))


def lagged_correlations(df: pd.DataFrame, horizons=config.HORIZONS) -> pd.DataFrame:
    """corr(x_t, y_{t+h}) for every covariate x, at lag 0 and each horizon h.

    Only past/current covariate values are paired with a future target, so this
    shows what a covariate known at forecast time can tell us about T at t+h.
    """
    measured = ~df[IMPUTED_COLUMN] if IMPUTED_COLUMN in df else pd.Series(True, index=df.index)
    target = df[TARGET].where(measured)
    out = {}
    for h in (0, *horizons):
        # Shift by clock time so a gap in the index can never pair the wrong hours.
        future = target.shift(-h, freq=config.FREQUENCY).reindex(df.index)
        out[f"h={h}"] = {c: df[c].where(measured).corr(future) for c in covariate_columns(df)}
    return pd.DataFrame(out)


@dataclass
class EdaStats:
    period: tuple[pd.Timestamp, pd.Timestamp]
    hours: int
    annual_means: pd.Series
    trend_per_decade: float
    daily: pd.DataFrame
    monthly: pd.Series
    acf: pd.Series
    lagged: pd.DataFrame
    covariate_corr: pd.DataFrame


def compute_stats(df: pd.DataFrame) -> EdaStats:
    y = measured_target(df)
    annual, trend = annual_trend(y)
    max_lag = max(config.HORIZONS) + config.SEASON_LENGTH
    numeric = df.drop(columns=[c for c in META_COLUMNS if c in df])
    if IMPUTED_COLUMN in df:
        numeric = numeric[~df[IMPUTED_COLUMN]]
    return EdaStats(
        period=(df.index.min(), df.index.max()),
        hours=len(df),
        annual_means=annual,
        trend_per_decade=trend,
        daily=daily_profile(y),
        monthly=monthly_means(y),
        acf=autocorrelation(y, max_lag),
        lagged=lagged_correlations(df),
        covariate_corr=numeric.corr(),
    )


# --- Figures -----------------------------------------------------------------
def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _spread(values: pd.Series, min_gap: float) -> pd.Series:
    """Nudge label positions apart so neighbours are at least min_gap apart."""
    order = values.sort_values()
    pos = order.to_numpy(dtype=float).copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (pos - order.to_numpy()).mean()  # re-centre so labels stay near their lines
    return pd.Series(pos - shift, index=order.index).reindex(values.index)


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def make_figures(df: pd.DataFrame, stats: EdaStats, out_dir: Path) -> list[Path]:
    """Draw every EDA figure into out_dir and return the file paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y = measured_target(df)
    unit = "°C"
    day = config.SEASON_LENGTH
    span = f"{stats.period[0]:%Y}–{stats.period[1]:%Y}, splits: {', '.join(config.EDA_SPLITS)}"
    paths = []

    # 1. Whole series with 30-day rolling mean (trailing window, no look-ahead).
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y.index, y, color="#b6d5f8", linewidth=0.4, label="hourly")
    ax.plot(y.index, y.rolling(day * 30, min_periods=day * 25).mean(), color=SERIES[0], linewidth=2,
            label="30-day trailing mean")
    legend = ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    for handle in legend.legend_handles:
        handle.set_linewidth(2)
    _style(ax, f"Hourly temperature, {span}", ylabel=unit)
    paths.append(_save(fig, out_dir / "01_target_timeseries.png"))

    # 2. Annual means and linear trend.
    fig, ax = plt.subplots(figsize=(7, 4))
    years = stats.annual_means.index.to_numpy(float)
    ax.plot(years, stats.annual_means, color=SERIES[0], linewidth=2, marker="o", markersize=8)
    fit = np.polyval(np.polyfit(years, stats.annual_means, 1), years)
    ax.plot(years, fit, color=TEXT_2, linewidth=1.5, linestyle="--")
    ax.annotate(f"trend {stats.trend_per_decade:+.2f} {unit}/decade",
                (years[-1], fit[-1]), xytext=(6, -14), textcoords="offset points", color=TEXT)
    ax.set_xticks(years)
    ax.set_xticklabels([f"{int(v)}" for v in years])
    _style(ax, "Annual mean temperature", ylabel=unit)
    paths.append(_save(fig, out_dir / "02_annual_mean_trend.png"))

    # 3. Daily profile by season, direct-labelled at the line ends.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ends = stats.daily.iloc[-1]
    label_y = _spread(ends, min_gap=0.06 * (stats.daily.max().max() - stats.daily.min().min()))
    for color, season in zip(SERIES, stats.daily.columns):
        s = stats.daily[season]
        ax.plot(s.index, s, color=color, linewidth=2)
        ax.annotate(f"{season}  (range {s.max() - s.min():.1f} {unit})", (day - 1, s.iloc[-1]),
                    xytext=(day - 0.6, label_y[season]), textcoords="data", va="center", color=TEXT,
                    annotation_clip=False)
    ax.set_xticks(range(0, day, 3))
    ax.set_xlim(0, day - 1)
    _style(ax, "Mean daily cycle by season (fixed-offset clock, no DST)", "hour of day", unit)
    paths.append(_save(fig, out_dir / "03_daily_profile_by_season.png"))

    # 4. Yearly cycle: distribution per month.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    groups = [y[y.index.month == m].dropna().to_numpy() for m in range(1, 13)]
    ax.boxplot(groups, widths=0.5, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor=SERIES[0]),
               medianprops=dict(color="#0e3d7e", linewidth=2),
               whiskerprops=dict(color=TEXT_2), capprops=dict(color=TEXT_2))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    _style(ax, "Yearly cycle: hourly temperature by month (whiskers 1.5 IQR)", ylabel=unit)
    paths.append(_save(fig, out_dir / "04_monthly_distribution.png"))

    # 5. Hour x month heatmap (sequential).
    table = hour_month_table(y)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(table, aspect="auto", cmap=SEQ_BLUE, origin="lower")
    ax.set_xticks(range(12))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_yticks(range(0, day, 3))
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(f"mean {unit}", color=TEXT_2)
    cbar.outline.set_visible(False)
    _style(ax, "Mean temperature by hour of day and month", "month", "hour of day")
    ax.grid(False)
    paths.append(_save(fig, out_dir / "05_hour_month_heatmap.png"))

    # 6. Autocorrelation with season length and horizons marked.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.vlines(stats.acf.index, 0, stats.acf, color=SERIES[0], linewidth=1)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    for lag in sorted({config.SEASON_LENGTH, *config.HORIZONS}):
        ax.axvline(lag, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.annotate(f"lag {lag}: {stats.acf[lag]:.2f}", (lag, stats.acf[lag]),
                    xytext=(4, 8), textcoords="offset points", color=TEXT)
    _style(ax, "Autocorrelation of hourly temperature", "lag (hours)", "ACF")
    paths.append(_save(fig, out_dir / "06_autocorrelation.png"))

    # 7. Covariate correlation matrix (diverging, centred on 0).
    corr = stats.covariate_corr
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color=SURFACE if abs(v) > 0.7 else TEXT)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.outline.set_visible(False)
    _style(ax, "Correlation between all variables (Pearson)")
    ax.grid(False)
    paths.append(_save(fig, out_dir / "07_correlation_matrix.png"))

    # 8. Covariate vs future target, per horizon (small multiples, one axis each).
    lagged = stats.lagged
    order = lagged["h=0"].abs().sort_values().index
    cols = list(lagged.columns)
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 5), sharey=True)
    for ax, col in zip(axes, cols):
        vals = lagged.loc[order, col]
        ax.barh(range(len(vals)), vals, color=[SERIES[0] if v >= 0 else "#ec4647" for v in vals],
                height=0.6)
        ax.set_xlim(-1, 1)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        _style(ax, f"T at t+{col[2:]} h" if col != "h=0" else "T at t (same hour)")
        ax.grid(True, axis="x", color=GRID)
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    fig.suptitle("Correlation of each covariate at hour t with temperature later",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    paths.append(_save(fig, out_dir / "08_covariate_lagged_correlation.png"))

    # 9. Distribution of the target.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y.dropna(), bins=80, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
    _style(ax, "Distribution of hourly temperature", unit, "hours")
    paths.append(_save(fig, out_dir / "09_target_distribution.png"))

    return paths


# --- Summary -----------------------------------------------------------------
def build_summary(stats: EdaStats, figures: list[Path]) -> str:
    """Markdown summary of the EDA numbers."""
    daily_range = (stats.daily.max() - stats.daily.min()).round(1)
    peak_hour = stats.daily.idxmax()
    lagged = stats.lagged.copy()
    lagged = lagged.reindex(lagged["h=0"].abs().sort_values(ascending=False).index)
    lags = sorted({1, config.SEASON_LENGTH, *config.HORIZONS})

    lines = [
        "# EDA summary: hourly temperature in Jena",
        "",
        f"Data: splits {', '.join(config.EDA_SPLITS)} only, {stats.period[0]} to "
        f"{stats.period[1]} ({stats.hours:,} hours). Validation ({config.VAL_START:%Y}) and "
        f"test ({config.TEST_START:%Y}) are not used, so nothing here can leak into tuning "
        "or evaluation. Imputed hours are excluded from all statistics.",
        "",
        "## Trend",
        "",
        stats.annual_means.round(2).rename("mean °C").rename_axis("year").to_frame().to_markdown(),
        "",
        f"Linear trend of annual means: **{stats.trend_per_decade:+.2f} °C per decade** "
        f"(only {len(stats.annual_means)} points, so weak evidence).",
        "",
        "## Daily seasonality",
        "",
        pd.DataFrame({"daily range °C": daily_range, "warmest hour": peak_hour,
                      "coldest hour": stats.daily.idxmin()}).to_markdown(),
        "",
        "## Yearly seasonality",
        "",
        stats.monthly.round(2).rename("mean °C").rename_axis("month").to_frame().T.to_markdown(),
        "",
        f"Yearly range of monthly means: {stats.monthly.max() - stats.monthly.min():.1f} °C "
        f"(coldest month {stats.monthly.idxmin()}, warmest {stats.monthly.idxmax()}).",
        "",
        "## Autocorrelation",
        "",
        stats.acf[lags].round(3).rename("ACF").to_frame().T.to_markdown(),
        "",
        "## Covariates: correlation of x at t with T at t + h",
        "",
        lagged.round(2).to_markdown(),
        "",
        "## Figures",
        "",
        *[f"- `{p.relative_to(config.PROJECT_ROOT).as_posix()}`" for p in figures],
        "",
    ]
    return "\n".join(lines)
