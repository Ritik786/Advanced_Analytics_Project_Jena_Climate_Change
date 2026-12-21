"""Tests for jena_forecast.eda on synthetic hourly data."""

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN, N_READINGS_COLUMN, SPLIT_COLUMN
from jena_forecast.eda import (
    annual_trend,
    autocorrelation,
    build_summary,
    compute_stats,
    daily_profile,
    hour_month_table,
    lagged_correlations,
    make_figures,
    measured_target,
    monthly_means,
    select_eda_data,
)

T = config.TARGET_COLUMN


def synthetic(years=(2009, 2010, 2011), trend_per_year=0.0):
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
            "p (mbar)": 990 + rng.normal(0, 5, len(idx)),
            "lead (x)": np.roll(temp, -24),  # equals T 24 h later
            SPLIT_COLUMN: "train",
            N_READINGS_COLUMN: 6,
            IMPUTED_COLUMN: False,
        },
        index=idx,
    )


def test_select_eda_data_keeps_only_training_split():
    df = synthetic()
    df.loc["2011", SPLIT_COLUMN] = "test"
    out = select_eda_data(df)
    assert set(out[SPLIT_COLUMN]) == {"train"}
    assert out.index.max().year == 2010


def test_select_eda_data_refuses_test_split():
    with pytest.raises(ValueError):
        select_eda_data(synthetic(), splits=("train", "test"))


def test_annual_trend_recovers_slope():
    means, per_decade = annual_trend(synthetic(trend_per_year=0.5)[T])
    assert len(means) == 3
    assert per_decade == pytest.approx(5.0, abs=0.3)


def test_daily_profile_finds_cycle():
    profile = daily_profile(synthetic()[T])
    assert profile.shape == (24, 4)
    assert (profile.idxmax() == 15).all()
    assert (profile.idxmin() == 3).all()


def test_monthly_means_show_yearly_cycle():
    m = monthly_means(synthetic()[T])
    assert m.idxmin() == 1 and m.idxmax() == 7


def test_autocorrelation_peaks_at_season_length():
    acf = autocorrelation(synthetic()[T], max_lag=48)
    L = config.SEASON_LENGTH
    assert acf[L] > acf[L - 1] and acf[L] > acf[L + 1]  # a local peak at the season length
    assert acf[L] > acf[L // 2]


def test_lagged_correlations_pair_covariate_now_with_future_target():
    lagged = lagged_correlations(synthetic(), horizons=(24,))
    assert list(lagged.columns) == ["h=0", "h=24"]
    # "lead (x)" at t equals T at t+24, so it must match T 24 h later almost perfectly.
    assert lagged.loc["lead (x)", "h=24"] == pytest.approx(1.0, abs=1e-6)
    assert lagged.loc["lead (x)", "h=24"] > lagged.loc["lead (x)", "h=0"]


def test_lagged_correlations_excludes_target_and_meta_columns():
    lagged = lagged_correlations(synthetic())
    assert T not in lagged.index
    assert SPLIT_COLUMN not in lagged.index


def test_make_figures_and_summary(tmp_path):
    df = synthetic()
    stats = compute_stats(df)
    paths = make_figures(df, stats, tmp_path)
    assert [p.name[:2] for p in paths] == [f"{i:02d}" for i in range(1, 10)]
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
    summary = build_summary(stats, [config.FIGURES_DIR / p.name for p in paths])
    for heading in ("## Trend", "## Daily seasonality", "## Yearly seasonality",
                    "## Autocorrelation", "## Covariates", "## Figures"):
        assert heading in summary
    # The summary must report the computed numbers, not just headings.
    assert f"{stats.trend_per_decade:+.2f} °C per decade" in summary
    assert f"{stats.acf[config.SEASON_LENGTH]:.3f}" in summary


def test_spread_keeps_labels_apart():
    from jena_forecast.eda import _spread

    out = _spread(pd.Series({"a": 8.3, "b": 8.6, "c": 0.0}), min_gap=1.0)
    assert abs(out["b"] - out["a"]) >= 1.0 - 1e-9
    assert list(out.index) == ["a", "b", "c"]


def test_select_eda_data_refuses_mislabelled_test_rows():
    df = synthetic(years=(2015, 2016))  # 2016 rows wrongly labelled "train"
    with pytest.raises(ValueError):
        select_eda_data(df)


def test_measured_target_masks_imputed_hours():
    df = synthetic()
    df.iloc[5, df.columns.get_loc(IMPUTED_COLUMN)] = True
    y = measured_target(df)
    assert np.isnan(y.iloc[5]) and y.drop(y.index[5]).notna().all()


def test_daily_profile_assigns_months_to_the_right_season():
    idx = pd.date_range("2009-01-01", "2009-12-31 23:00", freq="h")
    code = {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}
    y = pd.Series(idx.month.map(code).astype(float), index=idx)
    profile = daily_profile(y)
    assert list(profile.columns) == ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"]
    for i, col in enumerate(profile.columns, start=1):
        assert (profile[col] == i).all()


def test_hour_month_table_layout():
    idx = pd.date_range("2009-01-01", "2009-12-31 23:00", freq="h")
    y = pd.Series(idx.hour + 100 * idx.month, index=idx, dtype=float)
    table = hour_month_table(y)
    assert table.shape == (config.SEASON_LENGTH, 12)
    assert table.loc[15, 7] == 715


def test_autocorrelation_ignores_missing_values():
    y = synthetic()[T]
    y.iloc[100:110] = np.nan
    acf = autocorrelation(y, max_lag=config.SEASON_LENGTH)
    assert np.isfinite(acf).all()


def test_lagged_correlations_shift_by_time_not_position():
    df = synthetic()
    df["next (x)"] = df[T].shift(-1, freq="h").reindex(df.index)  # equals T one hour later
    df = df.drop(df.index[1000:1005])  # a gap in the index
    lagged = lagged_correlations(df, horizons=(1,))
    assert lagged.loc["next (x)", "h=1"] == pytest.approx(1.0, abs=1e-9)


def test_lagged_correlations_skip_imputed_hours():
    df = synthetic()
    df["copy (x)"] = df[T]
    df.iloc[:50, df.columns.get_loc(T)] = 500.0  # garbage, flagged as imputed
    df.iloc[:50, df.columns.get_loc(IMPUTED_COLUMN)] = True
    lagged = lagged_correlations(df, horizons=(1,))
    assert lagged.loc["copy (x)", "h=0"] == pytest.approx(1.0, abs=1e-9)


def test_compute_stats_correlation_matrix_has_no_meta_columns():
    stats = compute_stats(synthetic())
    for col in (SPLIT_COLUMN, N_READINGS_COLUMN, IMPUTED_COLUMN):
        assert col not in stats.covariate_corr.columns


def _load_run_eda():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_eda.py"
    spec = importlib.util.spec_from_file_location("run_eda", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_eda_script_writes_figures_and_summary(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    synthetic().to_parquet(data)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "EDA_SUMMARY_PATH", tmp_path / "eda_summary.md")

    assert _load_run_eda().main() == 0
    assert len(list((tmp_path / "figures").glob("*.png"))) == 9
    assert "## Trend" in (tmp_path / "eda_summary.md").read_text(encoding="utf-8")


def test_run_eda_script_fails_cleanly_without_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", tmp_path / "missing.parquet")
    assert _load_run_eda().main() == 1
