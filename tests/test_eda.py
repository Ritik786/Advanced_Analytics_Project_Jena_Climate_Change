"""Tests for jena_forecast.eda, one block per requirement of the exploratory-analysis spec.

Synthetic hourly data only.
"""

import importlib.util
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN, N_READINGS_COLUMN, SPLIT_COLUMN
from jena_forecast import eda
from jena_forecast.eda import (
    FIGURE_NAMES,
    annual_trend,
    autocorrelation,
    build_summary,
    compute_stats,
    daily_profile,
    example_week,
    hour_month_table,
    hourly_means,
    lagged_correlations,
    make_figures,
    measured_target,
    monthly_means,
    partial_autocorrelation,
    require_training,
    select_eda_data,
    stationarity_tests,
    stl_decomposition,
)

T = config.TARGET_COLUMN
RH, P, WV = config.EDA_COVARIATES


def synthetic(years=(2013, 2014), trend_per_year=0.0):
    idx = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    hour = idx.hour.to_numpy()
    doy = idx.day_of_year.to_numpy()
    year_frac = (idx.year - years[0]).to_numpy()
    rng = np.random.default_rng(config.SEED)
    temp = (
        10
        - 10 * np.cos(2 * np.pi * (doy - 15) / 365.25)  # coldest mid-January
        - 4 * np.cos(2 * np.pi * (hour - 3) / 24)  # coldest 03:00, warmest 15:00
        + trend_per_year * year_frac
        + rng.normal(0, 0.5, len(idx))
    )
    return pd.DataFrame(
        {
            T: temp,
            P: 990 + rng.normal(0, 5, len(idx)),
            RH: 80 - temp + rng.normal(0, 1, len(idx)),
            WV: np.abs(rng.normal(2, 1, len(idx))),
            SPLIT_COLUMN: "train",
            N_READINGS_COLUMN: 6,
            IMPUTED_COLUMN: False,
        },
        index=idx,
    )


@pytest.fixture(scope="module")
def data():
    return synthetic()


@pytest.fixture(scope="module")
def stats(data):
    return compute_stats(data)


# --- Requirement: Training data only -----------------------------------------
def test_select_eda_data_keeps_only_training_rows():
    df = synthetic(years=(2014, 2015))
    df.loc["2015", SPLIT_COLUMN] = "val"
    out = select_eda_data(df)
    assert out.index.max() <= config.TRAIN_END
    assert set(out[SPLIT_COLUMN]) == {"train"}


def test_mislabelled_validation_or_test_rows_are_refused():
    df = synthetic(years=(2014, 2016))  # 2015/2016 rows wrongly labelled "train"
    with pytest.raises(ValueError):
        select_eda_data(df)


@pytest.mark.parametrize(
    "func",
    [annual_trend, hourly_means, monthly_means, daily_profile, hour_month_table,
     autocorrelation, partial_autocorrelation, stationarity_tests, stl_decomposition,
     example_week],
)
def test_every_series_function_refuses_data_after_training(func):
    y = synthetic(years=(2014, 2015))[T]
    with pytest.raises(ValueError, match="training"):
        func(y)


@pytest.mark.parametrize("func", [compute_stats, lagged_correlations, measured_target])
def test_every_frame_function_refuses_data_after_training(func):
    with pytest.raises(ValueError, match="training"):
        func(synthetic(years=(2014, 2015)))


def test_require_training_refuses_non_train_split_labels():
    df = synthetic(years=(2014,))
    df[SPLIT_COLUMN] = "val"
    with pytest.raises(ValueError):
        require_training(df)


# --- Requirement: Overview plots ---------------------------------------------
@pytest.mark.slow
def test_overview_figures_exist(tmp_path, data, stats):
    paths = make_figures(data, stats, tmp_path)
    names = [p.name for p in paths]
    assert names == list(FIGURE_NAMES)
    for overview in ("01_target_timeseries.png", "02_example_week.png",
                     "03_mean_by_hour_of_day.png", "04_mean_by_month.png"):
        img = mpimg.imread(tmp_path / overview)
        assert img.shape[0] > 100 and img.shape[1] > 100  # a real PNG, not an empty file


@pytest.mark.slow
def test_figures_have_axis_labels_with_units(monkeypatch, tmp_path, data, stats):
    labels = []
    original = eda._style

    def spy(ax, title, xlabel="", ylabel=""):
        labels.append((title, xlabel, ylabel))
        original(ax, title, xlabel, ylabel)

    monkeypatch.setattr(eda, "_style", spy)
    make_figures(data, stats, tmp_path)
    by_title = {t: (x, y) for t, x, y in labels}
    for title_start in ("Hourly temperature", "Example week", "Average temperature by hour",
                        "Average temperature by month"):
        x, y = next(v for t, v in by_title.items() if t.startswith(title_start))
        assert x, f"{title_start}: missing x label"
        assert "°C" in y, f"{title_start}: y label without unit"


def test_example_week_is_seven_full_days(data):
    week = example_week(data[T], pd.Timestamp("2014-07-07"))
    assert len(week) == 7 * config.SEASON_LENGTH
    assert week.index[0] == pd.Timestamp("2014-07-07")


def test_example_week_default_is_in_training_period():
    assert config.TRAIN_START <= config.EDA_EXAMPLE_WEEK_START
    assert config.EDA_EXAMPLE_WEEK_START + pd.Timedelta(days=7) <= config.TRAIN_END


def test_hourly_and_monthly_means(data):
    h = hourly_means(data[T])
    m = monthly_means(data[T])
    assert len(h) == config.SEASON_LENGTH and h.idxmax() == 15 and h.idxmin() == 3
    assert len(m) == 12 and m.idxmin() == 1 and m.idxmax() == 7


def test_daily_profile_assigns_months_to_the_right_season():
    idx = pd.date_range("2009-01-01", "2009-12-31 23:00", freq="h")
    code = {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}
    y = pd.Series(idx.month.map(code).astype(float), index=idx)
    profile = daily_profile(y)
    assert list(profile.columns) == list(eda.SEASONS)
    for i, col in enumerate(profile.columns, start=1):
        assert (profile[col] == i).all()


def test_hour_month_table_layout():
    idx = pd.date_range("2009-01-01", "2009-12-31 23:00", freq="h")
    y = pd.Series(idx.hour + 100 * idx.month, index=idx, dtype=float)
    table = hour_month_table(y)
    assert table.shape == (config.SEASON_LENGTH, 12)
    assert table.loc[15, 7] == 715


def test_annual_trend_recovers_slope():
    means, per_decade = annual_trend(synthetic(years=(2012, 2013, 2014), trend_per_year=0.5)[T])
    assert len(means) == 3
    assert per_decade == pytest.approx(5.0, abs=0.3)


# --- Requirement: Seasonal decomposition -------------------------------------
def test_stl_uses_season_length_from_config(monkeypatch):
    seen = {}
    real_stl = eda.STL

    def spy(values, period):
        seen["period"] = period
        return real_stl(values, period=period)

    monkeypatch.setattr(eda, "STL", spy)
    stl_decomposition(synthetic(years=(2014,))[T].iloc[: 24 * 60])
    assert seen["period"] == config.SEASON_LENGTH == 24


def test_stl_components_add_up():
    y = synthetic(years=(2014,))[T].iloc[: 24 * 60]
    res = stl_decomposition(y)
    np.testing.assert_allclose(res.trend + res.seasonal + res.resid, y.to_numpy())


# --- Requirement: Autocorrelation --------------------------------------------
def test_acf_and_pacf_cover_lags_0_to_168(stats):
    assert list(stats.acf.index) == list(range(0, 169))
    assert list(stats.pacf.index) == list(range(0, 169))
    assert max(config.HORIZONS) == 168


def test_acf_peaks_at_season_length(stats):
    L = config.SEASON_LENGTH
    assert stats.acf[L] > stats.acf[L - 1] and stats.acf[L] > stats.acf[L + 1]


def test_acf_ignores_missing_values(data):
    y = data[T].copy()
    y.iloc[100:110] = np.nan
    assert np.isfinite(autocorrelation(y, max_lag=48)).all()


def test_measured_target_masks_imputed_hours(data):
    df = data.copy()
    df.iloc[5, df.columns.get_loc(IMPUTED_COLUMN)] = True
    y = measured_target(df)
    assert np.isnan(y.iloc[5]) and y.drop(y.index[5]).notna().all()


# --- Requirement: Stationarity tests -----------------------------------------
def test_stationarity_tests_return_adf_and_kpss():
    rng = np.random.default_rng(config.SEED)
    idx = pd.date_range("2014-01-01", periods=2000, freq="h")
    white_noise = pd.Series(rng.normal(size=2000), index=idx)
    random_walk = pd.Series(rng.normal(size=2000).cumsum(), index=idx)

    noise = {t.name: t for t in stationarity_tests(white_noise)}
    walk = {t.name: t for t in stationarity_tests(random_walk)}
    assert set(noise) == {"ADF", "KPSS"}
    assert noise["ADF"].p_value < 0.05 and walk["ADF"].p_value > 0.05
    assert walk["KPSS"].p_value < 0.05
    assert noise["ADF"].interpretation.startswith("p < 0.05")


def test_summary_reports_both_tests_with_interpretation(tmp_path, data, stats):
    summary = build_summary(stats, [config.FIGURES_DIR / n for n in FIGURE_NAMES])
    section = summary.split("## Stationarity tests")[1].split("\n## ")[0]
    for t in stats.stationarity:
        assert f"- **{t.name}**: {t.interpretation}" in section
        assert t.name in section.split("- **")[0]  # also in the results table


# --- Requirement: Correlation with covariates --------------------------------
def test_covariate_table_has_spec_covariates_and_lags(stats):
    table = stats.covariate_table
    assert list(table.index) == list(config.EDA_COVARIATES)
    assert list(table.columns) == [f"lag {k}" for k in (0, *config.HORIZONS)]
    assert table.notna().all().all()


def test_lag_means_covariate_k_hours_earlier():
    df = synthetic(years=(2014,))
    df["T earlier (x)"] = df[T].shift(-24, freq="h").reindex(df.index)  # x_t = T_{t+24}
    table = lagged_correlations(df, lags=(0, 24), covariates=["T earlier (x)"])
    # T_t correlated with x_{t-24} = T_t exactly
    assert table.loc["T earlier (x)", "lag 24"] == pytest.approx(1.0, abs=1e-9)
    assert table.loc["T earlier (x)", "lag 0"] < 1.0


def test_lagged_correlations_shift_by_time_not_position():
    df = synthetic(years=(2014,))
    df["x"] = df[T].shift(-1, freq="h").reindex(df.index)
    df = df.drop(df.index[1000:1005])  # gap in the index
    assert lagged_correlations(df, lags=(1,), covariates=["x"]).iloc[0, 0] == pytest.approx(1.0)


def test_lagged_correlations_skip_imputed_hours():
    df = synthetic(years=(2014,))
    df["copy (x)"] = df[T]
    df.iloc[:50, df.columns.get_loc(T)] = 500.0
    df.iloc[:50, df.columns.get_loc(IMPUTED_COLUMN)] = True
    table = lagged_correlations(df, lags=(0,), covariates=["copy (x)"])
    assert table.iloc[0, 0] == pytest.approx(1.0, abs=1e-9)


def test_correlation_matrix_has_no_meta_columns(stats):
    for col in (SPLIT_COLUMN, N_READINGS_COLUMN, IMPUTED_COLUMN):
        assert col not in stats.covariate_corr.columns


# --- Summary and script ------------------------------------------------------
def test_summary_reports_computed_numbers(stats):
    summary = build_summary(stats, [config.FIGURES_DIR / n for n in FIGURE_NAMES])
    for heading in ("## Trend", "## Daily seasonality", "## Yearly seasonality",
                    "## Autocorrelation", "## Stationarity tests", "## Covariates", "## Figures"):
        assert heading in summary
    assert f"{stats.trend_per_decade:+.2f} °C per decade" in summary
    assert f"{stats.acf[config.SEASON_LENGTH]:.3f}" in summary


def test_spread_keeps_labels_apart():
    out = eda._spread(pd.Series({"a": 8.3, "b": 8.6, "c": 0.0}), min_gap=1.0)
    assert abs(out["b"] - out["a"]) >= 1.0 - 1e-9
    assert list(out.index) == ["a", "b", "c"]


def _load_run_eda():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_eda.py"
    spec = importlib.util.spec_from_file_location("run_eda", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
def test_run_eda_script_writes_figures_summary_and_table(tmp_path, monkeypatch):
    data_path = tmp_path / "hourly.parquet"
    synthetic(years=(2014, 2015)).assign(
        **{SPLIT_COLUMN: lambda d: np.where(d.index.year == 2015, "val", "train")}
    ).to_parquet(data_path)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data_path)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "EDA_SUMMARY_PATH", tmp_path / "eda_summary.md")
    monkeypatch.setattr(config, "EDA_COVARIATE_TABLE_PATH", tmp_path / "cov.csv")

    assert _load_run_eda().main() == 0
    assert len(list((tmp_path / "figures").glob("*.png"))) == len(FIGURE_NAMES)
    table = pd.read_csv(tmp_path / "cov.csv", index_col=0)
    assert list(table.columns) == [f"lag {k}" for k in (0, *config.HORIZONS)]
    assert "## Stationarity tests" in (tmp_path / "eda_summary.md").read_text(encoding="utf-8")


def test_run_eda_script_fails_cleanly_without_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", tmp_path / "missing.parquet")
    assert _load_run_eda().main() == 1


def test_annual_trend_needs_two_complete_years():
    means, per_decade = annual_trend(synthetic(years=(2014,))[T])
    assert len(means) == 1 and np.isnan(per_decade)
