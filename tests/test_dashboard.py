"""Tests for the dashboard (spec: dashboard).

Synthetic results and forecast files are written with the backtest's own
`save_forecasts`, so the dashboard reads exactly what the scripts write.
"""

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config, dashboard as db
from jena_forecast.backtest import FORECAST_FILE_COLUMNS, forecast_file, save_forecasts

APP = Path(db.__file__)
P15 = (config.VAL_START, config.VAL_END)
SMALL_END = config.VAL_START + pd.Timedelta(days=21) - pd.Timedelta(hours=1)
H = config.HORIZONS


def fake_forecasts(models, step, start=config.VAL_START, end=SMALL_END, bands=()):
    rng = np.random.default_rng(config.SEED)
    targets = pd.date_range(start, end, freq="h")
    actual = 10 + 5 * np.sin(2 * np.pi * targets.hour / 24)
    rows = []
    for k, m in enumerate(models):
        for h in H:
            origins = targets - pd.Timedelta(hours=h)
            keep = ((origins - (start - pd.Timedelta(hours=max(H)))) // pd.Timedelta(hours=1)) % step == 0
            f = actual + rng.normal(0, 0.5 + k + h / 100, len(targets))
            rows.append(pd.DataFrame({
                "model": m, "origin": origins[keep], "target": targets[keep], "horizon": h,
                "forecast": f[keep],
                "q10": f[keep] - 2 if m in bands else np.nan,
                "q90": f[keep] + 2 if m in bands else np.nan,
                "actual": actual[keep],
            }))
    return pd.concat(rows, ignore_index=True)


def fake_results(fc, step, start=config.VAL_START, end=SMALL_END):
    err = fc["forecast"] - fc["actual"]
    g = fc.assign(ae=err.abs(), se=err**2).groupby(["model", "horizon"])
    out = g.agg(n_origins=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean")).reset_index()
    out["rmse"] = np.sqrt(out.pop("mse"))
    out["mase"] = out["mae"] / 2.6
    out["coverage"] = np.nan
    out["flag"] = ""
    out["period_start"], out["period_end"], out["origin_step"] = start, end, step
    out["run_date"] = "2026-12-26"
    return out


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """results.csv + forecast files like the scripts write; no RPT-1 results."""
    fdir = tmp_path / "forecasts"
    hourly = fake_forecasts(["Naive", "SES", "LightGBM"], 1)
    sparse = fake_forecasts(["Naive", "Chronos2(ctx=512)", "Chronos2+cov(ctx=512)"], 168,
                            bands=("Chronos2(ctx=512)", "Chronos2+cov(ctx=512)"))
    save_forecasts(hourly, config.VAL_START, SMALL_END, 1, fdir)
    save_forecasts(sparse, config.VAL_START, SMALL_END, 168, fdir)
    results = pd.concat([fake_results(hourly, 1), fake_results(sparse, 168)], ignore_index=True)
    results.to_csv(tmp_path / "results.csv", index=False)
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")
    monkeypatch.setattr(config, "RPT_RESULTS_CSV", tmp_path / "results_rpt1.csv")  # not there
    monkeypatch.setattr(config, "FORECASTS_DIR", fdir)
    return results, pd.concat([hourly, sparse])


def period_of(results):
    return db.periods(results)[0]


# --- Saving forecast files (backtest) ---------------------------------------------
def test_save_forecasts_writes_one_file_per_model(tmp_path):
    fc = fake_forecasts(["Naive", "Chronos2+cov(ctx=512)"], 1)
    paths = save_forecasts(fc, config.VAL_START, SMALL_END, 1, tmp_path)
    assert [p.name for p in paths] == [
        "20150101-20150121_step1_Naive.parquet",
        "20150101-20150121_step1_Chronos2-cov-ctx-512.parquet",
    ]
    back = pd.read_parquet(paths[1])
    assert list(back.columns) == FORECAST_FILE_COLUMNS
    assert (back["model"] == "Chronos2+cov(ctx=512)").all() and (back["origin_step"] == 1).all()
    assert len(back) == (fc["model"] == "Chronos2+cov(ctx=512)").sum()


def test_forecast_file_names_differ_per_period_and_step(tmp_path):
    a = forecast_file("Naive", config.VAL_START, config.VAL_END, 1, tmp_path)
    b = forecast_file("Naive", config.VAL_START, config.VAL_END, 168, tmp_path)
    c = forecast_file("Naive", config.TEST_START, config.TEST_END, 1, tmp_path)
    assert len({a, b, c}) == 3
    assert forecast_file("x", *P15, 1).parent == config.FORECASTS_DIR


# --- Requirement: Read saved results only -------------------------------------------
def test_dashboard_imports_nothing_that_trains():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
    allowed = {"__future__", "__future__.annotations", "re", "pathlib", "pathlib.Path", "numpy",
               "pandas", "plotly.graph_objects", "streamlit", "jena_forecast",
               "jena_forecast.config"}
    assert imported <= allowed, imported - allowed


def test_missing_rpt1_results_are_skipped(saved):
    results = db.load_results()
    assert not config.RPT_RESULTS_CSV.exists()
    assert "RPT-1" not in set(results["model"]) and len(results) == len(saved[0])


def test_rpt1_results_are_added_when_present(saved, tmp_path):
    rpt = fake_forecasts(["Naive", "RPT-1"], 168)
    fake_results(rpt, 168).to_csv(config.RPT_RESULTS_CSV, index=False)
    results = db.load_results()
    assert "RPT-1" in set(results["model"])
    # Naive at step 168 is in both files: kept once, from results.csv
    naive = results[(results["model"] == "Naive") & (results["origin_step"] == 168)]
    assert len(naive) == len(H)
    original = saved[0][(saved[0]["model"] == "Naive") & (saved[0]["origin_step"] == 168)]
    np.testing.assert_allclose(naive.sort_values("horizon")["rmse"],
                               original.sort_values("horizon")["rmse"])


def test_no_saved_files_give_empty_tables(tmp_path):
    assert db.load_results([tmp_path / "nope.csv"]).empty
    assert db.load_forecasts(tmp_path / "nothing").empty


# Scenario: Fast start
def test_app_starts_fast_without_errors(saved, tmp_path):
    from streamlit.testing.v1 import AppTest

    # Streamlit's own one-off start-up (it scans every installed package for components,
    # several seconds in this venv) is not the dashboard's: warm it up on a trivial app.
    trivial = tmp_path / "trivial.py"
    trivial.write_text("import streamlit as st\nst.write('warm-up')\n", encoding="utf-8")
    AppTest.from_file(str(trivial), default_timeout=60).run()

    t0 = time.time()
    at = AppTest.from_file(str(APP), default_timeout=10).run()
    assert time.time() - t0 < 10
    assert not at.exception
    assert len(at.dataframe) == 1 and len(at.get("plotly_chart")) == 1


def test_app_without_results_says_so(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "none.csv")
    monkeypatch.setattr(config, "RPT_RESULTS_CSV", tmp_path / "none2.csv")
    at = AppTest.from_file(str(APP), default_timeout=10).run()
    assert not at.exception and at.warning and "No saved results" in at.warning[0].value


def test_cache_key_changes_when_a_results_file_appears(saved):
    files = [config.RESULTS_CSV, config.RPT_RESULTS_CSV]
    before = db.file_stamps(files)
    rpt = fake_forecasts(["RPT-1"], 168)
    fake_results(rpt, 168).to_csv(config.RPT_RESULTS_CSV, index=False)
    assert db.file_stamps(files) != before
    assert before[1][1] is None  # missing file


def test_app_shows_rpt1_after_its_results_are_added(saved):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=10).run()
    at.selectbox[1].set_value(168).run()
    assert "RPT-1" not in at.multiselect[0].options
    rpt = fake_forecasts(["RPT-1"], 168)
    fake_results(rpt, 168).to_csv(config.RPT_RESULTS_CSV, index=False)
    save_forecasts(rpt, config.VAL_START, SMALL_END, 168, config.FORECASTS_DIR)
    at.run()
    assert not at.exception and "RPT-1" in at.multiselect[0].options


# --- Requirement: Model and horizon selection ---------------------------------------
def test_models_listed_per_period_and_step(saved):
    results = saved[0]
    period = period_of(results)
    assert db.models_for(results, period, 1) == ["Naive", "SES", "LightGBM"]
    assert db.models_for(results, period, 168) == ["Naive", "Chronos2(ctx=512)", "Chronos2+cov(ctx=512)"]
    assert db.origin_steps(results, period) == [1, 168]  # tie on model count: hourly first


# Scenario: Selection updates views
def test_changing_the_horizon_updates_table_and_plot(saved):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=10).run()
    before_table = at.dataframe[0].value.copy()
    before_plot = at.get("plotly_chart")[0].proto.spec
    at.radio[0].set_value(168).run()
    after_table = at.dataframe[0].value
    assert not at.exception
    assert not np.allclose(before_table["RMSE"].to_numpy(), after_table["RMSE"].to_numpy())
    assert at.get("plotly_chart")[0].proto.spec != before_plot


def test_horizon_choices_are_the_config_horizons(saved):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=10).run()
    assert list(at.radio[0].options) == [f"{h} h" for h in H]


# --- Requirement: Actual vs. forecast plot --------------------------------------------
def test_actual_comes_from_all_saved_files_of_the_period(saved):
    results, fc = saved
    period = period_of(results)
    week = db.weeks(period)[1]
    actual = db.actual_series(db.load_forecasts(), period, week)
    assert len(actual) == 7 * 24 and actual.index.min() == week
    expected = fc.drop_duplicates("target").set_index("target")["actual"]
    np.testing.assert_allclose(actual.to_numpy(), expected.loc[actual.index].to_numpy())


def test_week_forecasts_are_the_selected_rows(saved):
    results, _ = saved
    period = period_of(results)
    week = db.weeks(period)[0]
    rows = db.week_forecasts(db.load_forecasts(), ["SES"], 24, period, 1, week)
    assert set(rows["model"]) == {"SES"} and (rows["horizon"] == 24).all()
    assert rows["target"].min() >= week and rows["target"].max() < week + db.WEEK
    assert len(rows) == 7 * 24  # hourly origins: every hour of the week


def figure_for(saved, models, step, horizon=24):
    results, _ = saved
    period = period_of(results)
    week = db.weeks(period)[1]
    forecasts = db.load_forecasts()
    fc = db.week_forecasts(forecasts, models, horizon, period, step, week)
    return db.forecast_figure(db.actual_series(forecasts, period, week), fc, models,
                              db.models_for(results, period, step), horizon, step)


# Scenario: Interval band
def test_chronos_band_is_a_shaded_area_with_hourly_origins(saved, tmp_path):
    # an hourly-origin Chronos-2 file, as the final 2016 run would save
    fc = fake_forecasts(["Chronos2(ctx=512)"], 1, bands=("Chronos2(ctx=512)",))
    save_forecasts(fc, config.VAL_START, SMALL_END, 1, config.FORECASTS_DIR)
    results = pd.concat([saved[0], fake_results(fc, 1)], ignore_index=True)
    fig = figure_for((results, None), ["Chronos2(ctx=512)", "Naive"], 1)
    bands = [t for t in fig.data if t.fill == "toself"]
    assert len(bands) == 1 and bands[0].name == "Chronos2(ctx=512) q10-q90"
    assert "rgba" in bands[0].fillcolor


def test_sparse_origins_show_the_band_as_error_bars(saved):
    fig = figure_for(saved, ["Chronos2(ctx=512)"], 168)
    trace = next(t for t in fig.data if t.name == "Chronos2(ctx=512)")
    assert trace.mode == "markers" and trace.error_y.array is not None
    assert all(t.fill != "toself" for t in fig.data)


def test_no_band_for_point_only_models(saved):
    fig = figure_for(saved, ["LightGBM", "SES"], 1)
    assert [t.name for t in fig.data] == ["Actual", "LightGBM", "SES"]
    assert all(t.fill != "toself" for t in fig.data)


def test_colour_follows_the_model_not_the_selection(saved):
    all_models = db.models_for(saved[0], period_of(saved[0]), 168)
    alone = db.model_style("Chronos2+cov(ctx=512)", all_models)
    assert alone == db.model_style("Chronos2+cov(ctx=512)", list(reversed(all_models)))
    assert db.model_style("Chronos2(ctx=512)", all_models)[0] == alone[0]  # same family colour
    assert db.model_style("Chronos2(ctx=512)", all_models)[1] != alone[1]  # different line style
    assert db.model_style("Naive", all_models)[0] != alone[0]


def test_app_plot_caps_the_number_of_models(saved):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=10).run()
    assert at.multiselect[0].max_selections == db.MAX_PLOTTED


# --- Requirement: Error table ------------------------------------------------------
# Scenario: Sorted table
def test_table_sorted_by_rmse_lowest_first(saved):
    results = saved[0]
    period = period_of(results)
    table = db.error_table(results, ["Naive", "SES", "LightGBM"], 24, period, 1)
    assert list(table["rmse"]) == sorted(table["rmse"])
    assert table.loc[0, "rmse"] == table["rmse"].min()
    assert {"rmse", "mae", "mase"} <= set(table.columns) and len(table) == 3


def test_best_values_highlighted(saved):
    results = saved[0]
    table = db.error_table(results, ["Naive", "SES", "LightGBM"], 1, period_of(results), 1)
    css = db.highlight_best(table)
    for c in db.METRICS:
        assert (css[c] != "").sum() >= 1
        assert (css.loc[table[c] == table[c].min(), c] == db.BEST_CELL).all()
    assert (css["model"] == "").all()


def test_app_table_shows_first_the_lowest_rmse(saved):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=10).run()
    shown = at.dataframe[0].value
    assert list(shown["RMSE"]) == sorted(shown["RMSE"])


# --- Requirement: Run command ---------------------------------------------------------
def test_readme_documents_the_run_command():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "streamlit run src/jena_forecast/dashboard.py" in readme


def test_period_labels_and_latest_first():
    results = pd.DataFrame({"period_start": [config.VAL_START, config.TEST_START],
                            "period_end": [config.VAL_END, config.TEST_END]})
    ps = db.periods(results)
    assert ps[0][0] == config.TEST_START  # 2016 first once it exists
    assert db.period_label(ps[0]).endswith("(test)") and db.period_label(ps[1]).endswith("(tuning)")
