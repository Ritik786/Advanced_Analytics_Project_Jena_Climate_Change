"""Exploratory data analysis of the prepared hourly data.

Spec: openspec/specs/exploratory-analysis/spec.md

Statistics are plain functions (tested); `make_figures` draws static PNGs.
Everything runs on the training period only: every function that takes data
calls `require_training`, which refuses data after config.TRAIN_END.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from statsmodels.tools.sm_exceptions import InterpolationWarning  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf  # noqa: E402

from jena_forecast import config  # noqa: E402
from jena_forecast.data import IMPUTED_COLUMN, N_READINGS_COLUMN, SPLIT_COLUMN  # noqa: E402

TARGET = config.TARGET_COLUMN
UNIT = "°C"
META_COLUMNS = (SPLIT_COLUMN, N_READINGS_COLUMN, IMPUTED_COLUMN)
SEASONS = {"Winter (DJF)": (12, 1, 2), "Spring (MAM)": (3, 4, 5),
           "Summer (JJA)": (6, 7, 8), "Autumn (SON)": (9, 10, 11)}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Palette (dataviz reference instance, light mode).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f3a3a3", "#c42b2c"])


# --- Training-only guard -----------------------------------------------------
def require_training(data: pd.Series | pd.DataFrame) -> None:
    """Raise if the data reaches past the training period (spec: Training data only)."""
    if len(data) and data.index.max() > config.TRAIN_END:
        raise ValueError(
            f"Exploratory analysis must use training data only (up to {config.TRAIN_END}); "
            f"got data until {data.index.max()}."
        )
    if isinstance(data, pd.DataFrame) and SPLIT_COLUMN in data:
        if (data[SPLIT_COLUMN] != "train").any():
            raise ValueError("Exploratory analysis must use rows of the 'train' split only.")


def select_eda_data(hourly: pd.DataFrame) -> pd.DataFrame:
    """The training rows of the prepared hourly data."""
    out = hourly[hourly[SPLIT_COLUMN] == "train"] if SPLIT_COLUMN in hourly else hourly
    require_training(out)
    return out


def measured_target(df: pd.DataFrame) -> pd.Series:
    """Target with imputed hours set to NaN, so statistics use real measurements only.

    Imputed hours are copies of the value one season earlier and would bias
    seasonal statistics such as the lag-24 autocorrelation.
    """
    require_training(df)
    y = df[TARGET]
    return y.where(~df[IMPUTED_COLUMN]) if IMPUTED_COLUMN in df else y


def covariate_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (*META_COLUMNS, TARGET)]


# --- Statistics --------------------------------------------------------------
def annual_trend(series: pd.Series) -> tuple[pd.Series, float]:
    """Annual means of complete years and the OLS slope in degrees per decade."""
    require_training(series)
    years = series.groupby(series.index.year)
    means = years.mean()[years.size() >= config.SEASON_LENGTH * 364]
    if len(means) < 2:
        return means, float("nan")  # a trend needs at least two complete years
    slope_per_year = np.polyfit(means.index.to_numpy(float), means.to_numpy(), 1)[0]
    return means, float(slope_per_year * 10)


def hourly_means(series: pd.Series) -> pd.Series:
    """Average value by hour of day."""
    require_training(series)
    return series.groupby(series.index.hour).mean()


def monthly_means(series: pd.Series) -> pd.Series:
    """Average value by calendar month (1-12)."""
    require_training(series)
    return series.groupby(series.index.month).mean()


def daily_profile(series: pd.Series) -> pd.DataFrame:
    """Mean value by hour of day (rows) for each season (columns)."""
    require_training(series)
    season = pd.Series(index=series.index, dtype="object")
    for name, months in SEASONS.items():
        season[series.index.month.isin(months)] = name
    return series.groupby([series.index.hour, season]).mean().unstack()[list(SEASONS)]


def hour_month_table(series: pd.Series) -> pd.DataFrame:
    """Mean value with hour of day as rows and month as columns."""
    require_training(series)
    return series.groupby([series.index.hour, series.index.month]).mean().unstack()


def example_week(series: pd.Series, start: pd.Timestamp | None = None) -> pd.Series:
    """Seven days of hourly values starting at `start` (default: config.EDA_EXAMPLE_WEEK_START)."""
    require_training(series)
    start = config.EDA_EXAMPLE_WEEK_START if start is None else start
    end = start + pd.Timedelta(days=7) - pd.Timedelta(hours=1)
    week = series.loc[start:end]
    if len(week) != 7 * config.SEASON_LENGTH:
        raise ValueError(f"Example week {start} is not fully inside the data.")
    return week


def stl_decomposition(series: pd.Series, period: int = config.SEASON_LENGTH):
    """STL decomposition with the daily period (spec: period 24 from config)."""
    require_training(series)
    return STL(series.to_numpy(), period=period).fit()


def autocorrelation(series: pd.Series, max_lag: int = max(config.HORIZONS)) -> pd.Series:
    """ACF for lags 0..max_lag; missing values are skipped."""
    require_training(series)
    values = acf(series.to_numpy(), nlags=max_lag, missing="conservative")
    return pd.Series(values, index=pd.RangeIndex(max_lag + 1, name="lag"))


def partial_autocorrelation(series: pd.Series, max_lag: int = max(config.HORIZONS)) -> pd.Series:
    """PACF for lags 0..max_lag (needs a series without missing values)."""
    require_training(series)
    values = pacf(series.to_numpy(), nlags=max_lag, method="ywm")
    return pd.Series(values, index=pd.RangeIndex(max_lag + 1, name="lag"))


@dataclass
class TestResult:
    name: str
    statistic: float
    p_value: float
    p_note: str  # "" or "p-value is a bound of the lookup table"
    interpretation: str


def stationarity_tests(series: pd.Series, alpha: float = 0.05) -> list[TestResult]:
    """ADF (H0: unit root) and KPSS (H0: level-stationary), with a one-line reading each."""
    require_training(series)
    values = series.to_numpy()
    adf_stat, adf_p, *_ = adfuller(values, autolag="AIC", result_object=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        kpss_stat, kpss_p, *_ = kpss(values, regression="c", nlags="auto")
    bounded = any(issubclass(w.category, InterpolationWarning) for w in caught)

    adf_text = (
        f"p < {alpha}: reject the unit root; no evidence of a stochastic trend."
        if adf_p < alpha else
        f"p ≥ {alpha}: cannot reject a unit root; the series may need differencing."
    )
    kpss_text = (
        f"p < {alpha}: reject level-stationarity; the mean level is not constant "
        "(seasonal cycle / slow changes)."
        if kpss_p < alpha else
        f"p ≥ {alpha}: cannot reject level-stationarity."
    )
    return [
        TestResult("ADF", float(adf_stat), float(adf_p), "", adf_text),
        TestResult("KPSS", float(kpss_stat), float(kpss_p),
                   "p-value is a bound of the lookup table" if bounded else "", kpss_text),
    ]


def lagged_correlations(
    df: pd.DataFrame, lags=(0, *config.HORIZONS), covariates: list[str] | None = None
) -> pd.DataFrame:
    """corr(T_t, x_{t-k}) for each covariate x and lag k (columns 'lag k').

    The covariate is lagged by k hours, i.e. its value k hours before the target
    hour; shifts are by clock time and imputed hours are skipped.
    """
    require_training(df)
    measured = ~df[IMPUTED_COLUMN] if IMPUTED_COLUMN in df else pd.Series(True, index=df.index)
    target = df[TARGET].where(measured)
    cols = covariates if covariates is not None else covariate_columns(df)
    out = {}
    for k in lags:
        out[f"lag {k}"] = {
            c: target.corr(
                df[c].where(measured).shift(k, freq=config.FREQUENCY).reindex(df.index)
            )
            for c in cols
        }
    return pd.DataFrame(out).rename_axis("covariate")


@dataclass
class EdaStats:
    period: tuple[pd.Timestamp, pd.Timestamp]
    hours: int
    annual_means: pd.Series
    trend_per_decade: float
    hourly: pd.Series
    monthly: pd.Series
    daily: pd.DataFrame
    acf: pd.Series
    pacf: pd.Series
    stationarity: list[TestResult]
    lagged: pd.DataFrame
    covariate_table: pd.DataFrame
    covariate_corr: pd.DataFrame


def compute_stats(df: pd.DataFrame) -> EdaStats:
    require_training(df)
    y = measured_target(df)
    filled = df[TARGET]  # PACF and the tests need a series without gaps
    annual, trend = annual_trend(y)
    numeric = df.drop(columns=[c for c in META_COLUMNS if c in df])
    if IMPUTED_COLUMN in df:
        numeric = numeric[~df[IMPUTED_COLUMN]]
    spec_covariates = [c for c in config.EDA_COVARIATES if c in df]
    return EdaStats(
        period=(df.index.min(), df.index.max()),
        hours=len(df),
        annual_means=annual,
        trend_per_decade=trend,
        hourly=hourly_means(y),
        monthly=monthly_means(y),
        daily=daily_profile(y),
        acf=autocorrelation(y),
        pacf=partial_autocorrelation(filled),
        stationarity=stationarity_tests(filled),
        lagged=lagged_correlations(df),
        covariate_table=lagged_correlations(df, covariates=spec_covariates),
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


def _lag_bars(ax, series: pd.Series, title: str, ylabel: str) -> None:
    ax.vlines(series.index, 0, series, color=SERIES[0], linewidth=1)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    for lag in sorted({config.SEASON_LENGTH, *config.HORIZONS}):
        ax.axvline(lag, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.annotate(f"lag {lag}: {series[lag]:.2f}", (lag, series[lag]),
                    xytext=(4, 8), textcoords="offset points", color=TEXT)
    ax.set_xlim(-2, series.index.max() + 2)
    _style(ax, title, "lag (hours)", ylabel)


FIGURE_NAMES = (
    "01_target_timeseries.png",
    "02_example_week.png",
    "03_mean_by_hour_of_day.png",
    "04_mean_by_month.png",
    "05_daily_profile_by_season.png",
    "06_monthly_distribution.png",
    "07_hour_month_heatmap.png",
    "08_annual_mean_trend.png",
    "09_stl_decomposition.png",
    "10_acf.png",
    "11_pacf.png",
    "12_correlation_matrix.png",
    "13_covariate_lagged_correlation.png",
    "14_target_distribution.png",
)


def make_figures(df: pd.DataFrame, stats: EdaStats, out_dir: Path) -> list[Path]:
    """Draw every EDA figure into out_dir and return the file paths."""
    require_training(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = measured_target(df)
    day = config.SEASON_LENGTH
    span = f"{stats.period[0]:%Y}–{stats.period[1]:%Y}, training period"
    names = iter(FIGURE_NAMES)
    paths = []

    # Full hourly series with 30-day rolling mean (trailing window, no look-ahead).
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y.index, y, color="#b6d5f8", linewidth=0.4, label="hourly")
    ax.plot(y.index, y.rolling(day * 30, min_periods=day * 25).mean(), color=SERIES[0],
            linewidth=2, label="30-day trailing mean")
    legend = ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    for handle in legend.legend_handles:
        handle.set_linewidth(2)
    _style(ax, f"Hourly temperature, {span}", "date", f"temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # One example week.
    week = example_week(y)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(week.index, week, color=SERIES[0], linewidth=2)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d %b"))
    _style(ax, f"Example week: {week.index[0]:%d %b %Y} – {week.index[-1]:%d %b %Y}",
           "date", f"temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # Average by hour of day.
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(stats.hourly.index, stats.hourly, color=SERIES[0], linewidth=2, marker="o",
            markersize=8)
    ax.set_xticks(range(0, day, 3))
    _style(ax, "Average temperature by hour of day", "hour of day",
           f"mean temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # Average by month.
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(stats.monthly.index, stats.monthly, color=SERIES[0], linewidth=2, marker="o",
            markersize=8)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS)
    _style(ax, "Average temperature by month", "month", f"mean temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # Daily profile by season, direct-labelled at the line ends.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ends = stats.daily.iloc[-1]
    label_y = _spread(ends, min_gap=0.06 * (stats.daily.max().max() - stats.daily.min().min()))
    for color, season in zip(SERIES, stats.daily.columns):
        s = stats.daily[season]
        ax.plot(s.index, s, color=color, linewidth=2)
        ax.annotate(f"{season}  (range {s.max() - s.min():.1f} {UNIT})", (day - 1, s.iloc[-1]),
                    xytext=(day - 0.6, label_y[season]), textcoords="data", va="center",
                    color=TEXT, annotation_clip=False)
    ax.set_xticks(range(0, day, 3))
    ax.set_xlim(0, day - 1)
    _style(ax, "Mean daily cycle by season (fixed-offset clock, no DST)", "hour of day",
           f"mean temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # Distribution per month.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    groups = [y[y.index.month == m].dropna().to_numpy() for m in range(1, 13)]
    ax.boxplot(groups, widths=0.5, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor=SERIES[0]),
               medianprops=dict(color="#0e3d7e", linewidth=2),
               whiskerprops=dict(color=TEXT_2), capprops=dict(color=TEXT_2))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS)
    _style(ax, "Yearly cycle: hourly temperature by month (whiskers 1.5 IQR)", "month",
           f"temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # Hour x month heatmap (sequential).
    table = hour_month_table(y)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(table, aspect="auto", cmap=SEQ_BLUE, origin="lower")
    ax.set_xticks(range(12))
    ax.set_xticklabels([m[0] for m in MONTHS])
    ax.set_yticks(range(0, day, 3))
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(f"mean temperature ({UNIT})", color=TEXT_2)
    cbar.outline.set_visible(False)
    _style(ax, "Mean temperature by hour of day and month", "month", "hour of day")
    ax.grid(False)
    paths.append(_save(fig, out_dir / next(names)))

    # Annual means and linear trend.
    fig, ax = plt.subplots(figsize=(7, 4))
    years = stats.annual_means.index.to_numpy(float)
    ax.plot(years, stats.annual_means, color=SERIES[0], linewidth=2, marker="o", markersize=8)
    if len(years) >= 2:
        fit = np.polyval(np.polyfit(years, stats.annual_means, 1), years)
        ax.plot(years, fit, color=TEXT_2, linewidth=1.5, linestyle="--")
        ax.annotate(f"trend {stats.trend_per_decade:+.2f} {UNIT}/decade",
                    (years[-1], fit[-1]), xytext=(6, -14), textcoords="offset points", color=TEXT)
    ax.set_xticks(years)
    ax.set_xticklabels([f"{int(v)}" for v in years])
    _style(ax, "Annual mean temperature", "year", f"mean temperature ({UNIT})")
    paths.append(_save(fig, out_dir / next(names)))

    # STL decomposition, period = SEASON_LENGTH.
    stl = stl_decomposition(df[TARGET])
    parts = [("observed", stl.observed), ("trend", stl.trend),
             (f"seasonal (period {day} h)", stl.seasonal), ("residual", stl.resid)]
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for ax, (label, values) in zip(axes, parts):
        ax.plot(df.index, values, color=SERIES[0], linewidth=0.5 if label != "trend" else 1.5)
        _style(ax, label, "", UNIT)
    axes[-1].set_xlabel("date", color=TEXT_2)
    fig.suptitle(f"STL decomposition of hourly temperature (period {day})", x=0.01,
                 ha="left", color=TEXT)
    fig.tight_layout()
    paths.append(_save(fig, out_dir / next(names)))

    # ACF and PACF, lags 0-168.
    fig, ax = plt.subplots(figsize=(10, 4))
    _lag_bars(ax, stats.acf, "Autocorrelation (ACF) of hourly temperature", "ACF")
    paths.append(_save(fig, out_dir / next(names)))
    fig, ax = plt.subplots(figsize=(10, 4))
    _lag_bars(ax, stats.pacf, "Partial autocorrelation (PACF) of hourly temperature", "PACF")
    paths.append(_save(fig, out_dir / next(names)))

    # Correlation matrix (diverging, centred on 0).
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
    cbar.set_label("Pearson correlation", color=TEXT_2)
    cbar.outline.set_visible(False)
    _style(ax, "Correlation between all variables (Pearson)", "variable", "variable")
    ax.grid(False)
    paths.append(_save(fig, out_dir / next(names)))

    # Covariate lagged k hours vs temperature (small multiples, one axis each).
    lagged = stats.lagged
    order = lagged["lag 0"].abs().sort_values().index
    cols = list(lagged.columns)
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 5), sharey=True)
    for ax, col in zip(axes, cols):
        vals = lagged.loc[order, col]
        ax.barh(range(len(vals)), vals, height=0.6,
                color=[SERIES[0] if v >= 0 else "#ec4647" for v in vals])
        ax.set_xlim(-1, 1)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        _style(ax, "same hour" if col == "lag 0" else f"covariate {col[4:]} h earlier",
               "correlation with T")
        ax.grid(True, axis="x", color=GRID)
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    fig.suptitle("Correlation of temperature with each covariate, by covariate lag",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    paths.append(_save(fig, out_dir / next(names)))

    # Distribution of the target.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y.dropna(), bins=80, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
    _style(ax, "Distribution of hourly temperature", f"temperature ({UNIT})", "hours")
    paths.append(_save(fig, out_dir / next(names)))

    return paths


# --- Summary -----------------------------------------------------------------
def build_summary(stats: EdaStats, figures: list[Path]) -> str:
    """Markdown summary of the EDA numbers."""
    daily_range = (stats.daily.max() - stats.daily.min()).round(1)
    lagged = stats.lagged.reindex(stats.lagged["lag 0"].abs().sort_values(ascending=False).index)
    lags = sorted({1, config.SEASON_LENGTH, *config.HORIZONS})
    tests = pd.DataFrame(
        {
            "statistic": [t.statistic for t in stats.stationarity],
            "p-value": [t.p_value for t in stats.stationarity],
            "note": [t.p_note for t in stats.stationarity],
        },
        index=[t.name for t in stats.stationarity],
    )

    lines = [
        "# EDA summary: hourly temperature in Jena",
        "",
        f"Data: training period only, {stats.period[0]} to {stats.period[1]} "
        f"({stats.hours:,} hours). Validation ({config.VAL_START:%Y}) and test "
        f"({config.TEST_START:%Y}) are not used. Imputed hours are excluded from means, "
        "ACF and correlations; STL, PACF and the stationarity tests need a gap-free series and "
        "use the filled series.",
        "",
        "## Trend",
        "",
        stats.annual_means.round(2).rename(f"mean {UNIT}").rename_axis("year").to_frame()
        .to_markdown(),
        "",
        f"Linear trend of annual means: **{stats.trend_per_decade:+.2f} {UNIT} per decade** "
        f"(only {len(stats.annual_means)} points, so weak evidence).",
        "",
        "## Daily seasonality",
        "",
        pd.DataFrame({f"daily range {UNIT}": daily_range, "warmest hour": stats.daily.idxmax(),
                      "coldest hour": stats.daily.idxmin()}).to_markdown(),
        "",
        "## Yearly seasonality",
        "",
        stats.monthly.round(2).rename(f"mean {UNIT}").rename_axis("month").to_frame().T
        .to_markdown(),
        "",
        f"Yearly range of monthly means: {stats.monthly.max() - stats.monthly.min():.1f} {UNIT} "
        f"(coldest month {stats.monthly.idxmin()}, warmest {stats.monthly.idxmax()}).",
        "",
        "## Autocorrelation",
        "",
        pd.DataFrame({"ACF": stats.acf[lags], "PACF": stats.pacf[lags]}).round(3).T.to_markdown(),
        "",
        "## Stationarity tests",
        "",
        tests.to_markdown(floatfmt=".4g"),
        "",
        *[f"- **{t.name}**: {t.interpretation}" for t in stats.stationarity],
        "",
        "## Covariates: correlation of T at t with the covariate k hours earlier",
        "",
        f"Spec covariates (saved as "
        f"`{config.EDA_COVARIATE_TABLE_PATH.relative_to(config.PROJECT_ROOT).as_posix()}`):",
        "",
        stats.covariate_table.round(3).to_markdown(),
        "",
        "All covariates:",
        "",
        lagged.round(2).to_markdown(),
        "",
        "## Figures",
        "",
        *[f"- `{p.relative_to(config.PROJECT_ROOT).as_posix()}`" for p in figures],
        "",
    ]
    return "\n".join(lines)
