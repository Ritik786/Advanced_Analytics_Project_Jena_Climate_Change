"""Tests for the final 2016 run and report (spec: evaluation, "Final evaluation report";
baseline-models, "Efficient refitting" for the test run)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.backtest import backtest, forecast_path, rolling_forecasts, save_forecasts
from jena_forecast.baselines import Naive, SingleExpSmoothing, TripleExpSmoothing, all_baselines
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.models import Forecast, Forecaster

T = config.TARGET_COLUMN
ROOT = Path(__file__).resolve().parents[1]
H = config.HORIZONS
SHORT_TEST_END = config.TEST_START + pd.Timedelta(days=21) - pd.Timedelta(hours=1)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hourly(start=config.VAL_END - pd.Timedelta(days=60), end=SHORT_TEST_END, seed=config.SEED):
    idx = pd.date_range(start + pd.Timedelta(hours=1), end, freq="h")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({T: 10 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.7, len(idx)),
                         IMPUTED_COLUMN: False}, index=idx)


class FitSpy(Forecaster):
    name = "Spy"

    def fit(self, y_train, past_covariates=None):
        self.fit_last = y_train.index[-1]
        return self

    def predict(self, history, horizon, past_covariates=None):
        return Forecast(np.full(horizon, float(history.iloc[-1])))


# --- Requirement: Efficient refitting (baseline-models: refit on train + validation) -------
def test_fit_end_per_model_in_the_backtest():
    df = hourly(start=config.TRAIN_END - pd.Timedelta(days=30))
    a, b = FitSpy(), FitSpy()
    b.name = "Spy2"
    backtest([a, b], df, config.TEST_START, SHORT_TEST_END, allow_test=True, origin_step=24,
             fit_ends={"Spy2": config.VAL_END})
    assert a.fit_last == config.TRAIN_END and b.fit_last == config.VAL_END


def test_fit_end_inside_the_period_is_refused():
    df = hourly()
    with pytest.raises(ValueError, match="inside the evaluation period"):
        rolling_forecasts(FitSpy(), df[T], config.TEST_START, SHORT_TEST_END,
                          fit_end=config.TEST_START + pd.Timedelta(days=1))


def test_run_all_refits_only_the_smoothing_models_on_2009_2015():
    module = load("run_all")
    ends = module.es_fit_ends(all_baselines())
    assert ends == {"SES": config.VAL_END, "Holt(damped)": config.VAL_END, "HoltWinters(m=24)": config.VAL_END}
    assert config.ES_FIT_END_FOR_TEST == config.VAL_END


def test_parameters_refit_on_the_longer_window_differ_and_stay_fixed():
    # noise around a level in 2014 (small alpha), a random walk in 2015 (alpha near 1)
    df = hourly(start=config.TRAIN_END - pd.Timedelta(days=40))
    rng = np.random.default_rng(3)
    in_2014 = df.index <= config.TRAIN_END
    df[T] = np.where(in_2014, 10 + rng.normal(0, 1, len(df)), 10 + np.cumsum(rng.normal(0, 1, len(df))))
    short, long_ = SingleExpSmoothing(), SingleExpSmoothing()
    rolling_forecasts(short, df[T], config.TEST_START, SHORT_TEST_END, origin_step=24)
    rolling_forecasts(long_, df[T], config.TEST_START, SHORT_TEST_END, origin_step=24, fit_end=config.VAL_END)
    assert short.alpha != long_.alpha  # estimated on different data
    before = long_.alpha
    long_.predict(df[T].loc[:config.TEST_START + pd.Timedelta(days=3)], 24)
    assert long_.alpha == before  # not re-estimated at an origin


# --- Requirement: Final evaluation report ------------------------------------------------
def test_final_origins_are_daily_at_midnight_and_shared():
    df = hourly(start=config.TRAIN_END - pd.Timedelta(days=30))
    _, fc = backtest([Naive(), TripleExpSmoothing()], df, config.TEST_START, SHORT_TEST_END,
                     allow_test=True, origin_step=config.FINAL_ORIGIN_STEP)
    assert (fc["origin"].dt.hour == 0).all()
    sets = fc.groupby(["model", "horizon"])["origin"].apply(frozenset).unstack("model")
    assert (sets["Naive"] == sets["HoltWinters(m=24)"]).all()


def test_forecast_path_matches_the_backtest_at_the_scored_horizons():
    df = hourly(start=config.TRAIN_END - pd.Timedelta(days=30))
    model = TripleExpSmoothing()
    _, fc = backtest([model], df, config.TEST_START, SHORT_TEST_END, allow_test=True,
                     origin_step=24, fit_ends={model.name: config.VAL_END})
    origin = config.TEST_START + pd.Timedelta(days=3)
    path = forecast_path(model, df, origin)
    assert len(path) == max(H) and path["target"].iloc[0] == origin + pd.Timedelta(hours=1)
    for h in H:
        row = fc[(fc["origin"] == origin) & (fc["horizon"] == h)]
        if not row.empty:
            assert path.loc[path["horizon"] == h, "forecast"].iloc[0] == pytest.approx(row["forecast"].iloc[0])
    changed = df.copy()
    changed.loc[changed.index > origin, T] += 50
    np.testing.assert_allclose(forecast_path(model, changed, origin)["forecast"], path["forecast"])


def test_forecast_path_needs_data_at_the_origin():
    with pytest.raises(ValueError):
        forecast_path(Naive().fit(hourly()[T]), hourly(), SHORT_TEST_END + pd.Timedelta(days=2))


def fake_final_outputs(tmp_path, monkeypatch, models=("Naive", "HoltWinters(m=24)", "LightGBM",
                                                      "Chronos2(ctx=2048)", "Chronos2+cov(ctx=2048)")):
    """2016 results, forecast files and example paths like run_all.py writes them."""
    rng = np.random.default_rng(1)
    targets = pd.date_range(config.TEST_START, config.TEST_END, freq="h")
    actual = pd.Series(10 + 5 * np.sin(2 * np.pi * targets.hour / 24), index=targets)
    noise = {"Naive": 2.0, "HoltWinters(m=24)": 1.8, "LightGBM": 1.3, "Chronos2(ctx=2048)": 1.1,
             "Chronos2+cov(ctx=2048)": 1.2, "RPT-1": 1.0}
    origins = pd.date_range(config.TEST_START - pd.Timedelta(hours=max(H)), config.TEST_END, freq="24h")
    rows = []
    for m in models:
        for h in H:
            t = origins + pd.Timedelta(hours=h)
            t = t[(t >= config.TEST_START) & (t <= config.TEST_END)]
            f = actual.loc[t].to_numpy() + rng.normal(0, noise[m] * (1 + h / 100), len(t))
            band = m.startswith("Chronos")
            rows.append(pd.DataFrame({"model": m, "origin": t - pd.Timedelta(hours=h), "target": t, "horizon": h,
                                      "forecast": f, "q10": f - 2 if band else np.nan,
                                      "q90": f + 2 if band else np.nan, "actual": actual.loc[t].to_numpy()}))
    fc = pd.concat(rows, ignore_index=True)
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")
    for name in ("RESULTS_FINAL_CSV", "FINAL_REPORT", "RPT_FINAL_RESULTS_CSV"):
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    for name in ("DM_TESTS_CSV", "ES_PARAMS_TEST_CSV", "EXAMPLE_WEEK_PATHS", "RPT_EXAMPLE_WEEK_PATHS"):
        monkeypatch.setattr(config, name, tmp_path / "results" / getattr(config, name).name)
    for name in ("FIG_RESULTS_BY_HORIZON", "FIG_EXAMPLE_WEEK"):
        monkeypatch.setattr(config, name, tmp_path / "figures" / getattr(config, name).name)
    from jena_forecast.backtest import append_results, score

    for m in models:
        part = fc[fc["model"] == m]
        save_forecasts(part, config.TEST_START, config.TEST_END, config.FINAL_ORIGIN_STEP)
        res = score(part, 2.6)
        res.insert(2, "origin_step", config.FINAL_ORIGIN_STEP)
        append_results(res, config.RESULTS_CSV, config.TEST_START, config.TEST_END)
    origin = config.FINAL_EXAMPLE_ORIGIN
    path_t = pd.date_range(origin + pd.Timedelta(hours=1), periods=max(H), freq="h")
    paths = pd.concat([pd.DataFrame({"model": m, "origin": origin, "horizon": np.arange(1, max(H) + 1),
                                     "target": path_t,
                                     "forecast": np.where(np.isin(np.arange(1, max(H) + 1), H) | (m != "LightGBM"),
                                                          actual.loc[path_t].to_numpy() + 1, np.nan),
                                     "q10": actual.loc[path_t].to_numpy() - 1, "q90": actual.loc[path_t].to_numpy() + 3,
                                     "actual": actual.loc[path_t].to_numpy()}) for m in models])
    (tmp_path / "results").mkdir(exist_ok=True)
    paths.to_parquet(config.EXAMPLE_WEEK_PATHS, index=False)
    pd.DataFrame({"model": ["HoltWinters(m=24)"], "alpha": [0.9], "beta": [0.0], "gamma": [0.1],
                  "phi": [None], "fit_end": [str(config.VAL_END)]}).to_csv(config.ES_PARAMS_TEST_CSV, index=False)
    return fc


def test_final_report_writes_table_dm_tests_figures_and_report(tmp_path, monkeypatch):
    fake_final_outputs(tmp_path, monkeypatch)
    assert load("final_report").main() == 0
    table = pd.read_csv(config.RESULTS_FINAL_CSV)
    assert set(table["model"]) == {"Naive", "HoltWinters(m=24)", "LightGBM", "Chronos2(ctx=2048)", "Chronos2+cov(ctx=2048)"}
    for h, part in table.groupby("horizon"):
        assert list(part["rmse"]) == sorted(part["rmse"])  # best first within each horizon
    assert {"rmse", "mae", "mase", "coverage", "flag", "n_origins"} <= set(table.columns)
    dm = pd.read_csv(config.DM_TESTS_CSV)
    assert set(zip(dm["versus"], dm["horizon"])) == {(v, h) for v in config.DM_VERSUS for h in config.DM_HORIZONS}
    assert (dm["model"] == "Chronos2(ctx=2048)").all()
    assert dict(zip(dm["horizon"], dm["lags"])) == {24: 0, 168: 6}
    assert config.FIG_RESULTS_BY_HORIZON.stat().st_size > 10_000 and config.FIG_EXAMPLE_WEEK.stat().st_size > 10_000
    text = config.FINAL_REPORT.read_text(encoding="utf-8")
    assert "Diebold-Mariano" in text and "not added yet" in text and "0.9" in text


def test_final_report_applies_the_leakage_rule_on_2016(tmp_path, monkeypatch, capsys):
    fc = fake_final_outputs(tmp_path, monkeypatch)
    cheat = fc[fc["model"] == "LightGBM"].assign(model="Cheat", forecast=lambda d: d["actual"] + 0.01)
    from jena_forecast.backtest import append_results, score

    res = score(cheat, 2.6)
    res.insert(2, "origin_step", config.FINAL_ORIGIN_STEP)
    append_results(res, config.RESULTS_CSV, config.TEST_START, config.TEST_END)
    save_forecasts(cheat, config.TEST_START, config.TEST_END, config.FINAL_ORIGIN_STEP)
    load("final_report").main()
    table = pd.read_csv(config.RESULTS_FINAL_CSV, keep_default_na=False)
    assert (table.loc[table["model"] == "Cheat", "flag"] == "check for leakage").all()
    assert (table.loc[table["model"] == "Naive", "flag"] == "").all()
    assert "Cheat: MAE below 50% of Naive" in capsys.readouterr().out


# Scenario: RPT-1 added later
def test_final_report_adds_rpt1_from_the_colab_files(tmp_path, monkeypatch):
    fc = fake_final_outputs(tmp_path, monkeypatch)
    from jena_forecast.backtest import score

    rpt = fc[fc["model"] == "Naive"].assign(model="RPT-1", forecast=lambda d: d["actual"] + 1.0)
    res = score(rpt, 2.6)
    res.insert(2, "origin_step", config.FINAL_ORIGIN_STEP)
    res.assign(period_start=str(config.TEST_START), period_end=str(config.TEST_END), flag="",
               run_date="2026-12-27").to_csv(config.RPT_FINAL_RESULTS_CSV, index=False)
    save_forecasts(rpt, config.TEST_START, config.TEST_END, config.FINAL_ORIGIN_STEP)
    assert load("final_report").main() == 0
    assert "RPT-1" in set(pd.read_csv(config.RESULTS_FINAL_CSV)["model"])
    assert "RPT-1" in set(pd.read_csv(config.RESULTS_CSV)["model"])
    assert "not added yet" not in config.FINAL_REPORT.read_text(encoding="utf-8")


def test_final_report_without_2016_results_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")
    # Isolate from the real Colab file, which would otherwise be merged in.
    monkeypatch.setattr(config, "RPT_FINAL_RESULTS_CSV", tmp_path / "missing_rpt1_final.csv")
    pd.DataFrame({"model": ["Naive"], "horizon": [1], "period_start": [str(config.VAL_START)],
                  "period_end": [str(config.VAL_END)], "origin_step": [1], "mae": [1.0]}).to_csv(
        config.RESULTS_CSV, index=False)
    with pytest.raises(ValueError, match="run_all.py --final-only"):
        load("final_report").main()


# --- RPT-1 2016 run (Colab) -----------------------------------------------------------
def test_run_rpt1_final_uses_2016_and_the_final_origins(tmp_path, monkeypatch):
    from test_rpt1 import FakeRegressor, frame as rpt_frame

    df = rpt_frame(end=config.TEST_START + pd.Timedelta(days=9) - pd.Timedelta(hours=1))
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="h")).interpolate().bfill()
    df[IMPUTED_COLUMN] = False
    data = tmp_path / "hourly.parquet"
    df.to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "TEST_END", df.index[-1])
    monkeypatch.setattr(config, "RPT_CONTEXT_SIZE", 100)
    monkeypatch.setattr(config, "FINAL_EXAMPLE_ORIGIN", config.TEST_START + pd.Timedelta(days=1))
    monkeypatch.setattr(config, "RPT_FINAL_RESULTS_CSV", tmp_path / "results_rpt1_final.csv")
    monkeypatch.setattr(config, "RPT_FINAL_REPORT", tmp_path / "rpt1_final.md")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "RPT_EXAMPLE_WEEK_PATHS", tmp_path / "results" / "paths.parquet")
    assert load("run_rpt1").main(regressor=FakeRegressor(), final=True) == 0
    out = pd.read_csv(config.RPT_FINAL_RESULTS_CSV)
    assert set(out["model"]) == {"Naive", "SeasonalNaive(m=24)", "RPT-1"}
    assert (out["origin_step"] == config.FINAL_ORIGIN_STEP).all()
    assert (pd.to_datetime(out["period_start"]) == config.TEST_START).all()
    rpt_fc = pd.read_parquet(next(config.FORECASTS_DIR.glob("*step24_RPT-1.parquet")))
    assert (rpt_fc["origin"].dt.hour == 0).all()
    paths = pd.read_parquet(config.RPT_EXAMPLE_WEEK_PATHS)
    assert (paths["model"] == "RPT-1").all() and paths["forecast"].notna().sum() == len(H)


def test_notebook_runs_the_final_rpt1_run_after_the_2015_run():
    nb = json.loads((ROOT / "notebooks" / "rpt1_colab.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    i_val = next(i for i, c in enumerate(code) if c.strip() == "!python scripts/run_rpt1.py")
    i_final = next(i for i, c in enumerate(code) if "run_rpt1.py --final" in c)
    assert i_val < i_final
    downloads = "\n".join(code[i_final:])
    assert "results_rpt1_final.csv" in downloads and "example_week_paths_rpt1.parquet" in downloads
    assert "step24_RPT-1.parquet" in downloads
