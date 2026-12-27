"""Tests for scripts/run_all.py (spec: testing-and-quality, "One-command pipeline").

The step scripts are replaced by recorders in the fast tests; the slow test runs the
real final 2016 step on small synthetic data with a fake Chronos-2 pipeline.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.foundation import Chronos2, LightGBMDirect, RPT1Direct

T = config.TARGET_COLUMN
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_all.py"


def load():
    spec = importlib.util.spec_from_file_location("run_all", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakePipeline:
    """Forecasts the last value, with q10/q90 at -/+1."""

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        last = float(inputs[0]["target"][-1])
        q = np.stack([np.full(prediction_length, last + k) for k in (-1, 0, 1)], axis=-1)
        return [q[None].astype(np.float32)], None


def tuning_rows(best=(2048, 512), period=(config.VAL_START, config.VAL_END)):
    """2015-style Chronos-2 tuning rows; `best` = (univariate, with covariates) winners."""
    rows = []
    for cov, win in ((False, best[0]), (True, best[1])):
        for ctx in config.CHRONOS_CONTEXT_LENGTHS:
            name = f"Chronos2{'+cov' if cov else ''}(ctx={ctx})"
            rows.append({"model": name, "horizon": config.CHRONOS_SELECTION_HORIZON,
                         "period_start": str(period[0]), "period_end": str(period[1]),
                         "origin_step": config.TUNING_ORIGIN_STEP,
                         "rmse": 1.0 if ctx == win else 2.0, "mae": 1.0})
    return pd.DataFrame(rows)


# --- Requirement: One-command pipeline ---------------------------------------------
def test_steps_run_in_order(monkeypatch):
    module = load()
    calls = []
    monkeypatch.setattr(module, "run_script", lambda name: calls.append(name) or 0)
    monkeypatch.setattr(module, "final_run", lambda **kw: calls.append(("final", kw)))
    assert module.main([]) == 0
    assert calls[:-1] == ["prepare_data", "run_eda", "run_backtest", "run_lightgbm", "run_chronos_tuning"]
    assert calls[-1][0] == "final" and calls[-1][1]["chronos"] and not calls[-1][1]["rpt"]


def test_options_skip_tuning_chronos_and_add_rpt(monkeypatch):
    module = load()
    calls = []
    monkeypatch.setattr(module, "run_script", lambda name: calls.append(name) or 0)
    monkeypatch.setattr(module, "final_run", lambda **kw: calls.append(("final", kw)))
    module.main(["--no-chronos", "--rpt"])
    assert "run_chronos_tuning" not in calls and "run_lightgbm" in calls
    assert not calls[-1][1]["chronos"] and calls[-1][1]["rpt"]
    calls.clear()
    module.main(["--skip-tuning"])
    assert calls[:-1] == ["prepare_data", "run_eda"]


def test_a_failing_step_stops_the_pipeline(monkeypatch):
    module = load()
    calls = []
    monkeypatch.setattr(module, "run_script", lambda name: calls.append(name) or (1 if name == "run_eda" else 0))
    monkeypatch.setattr(module, "final_run", lambda **kw: calls.append("final"))
    assert module.main([]) == 1
    assert calls == ["prepare_data", "run_eda"]


def test_chronos_uses_the_frozen_context_lengths():
    models = load().chosen_chronos()
    assert [(m.context_length, m.use_covariates) for m in models] == [
        (config.CHRONOS_FINAL_CONTEXT["univariate"], False),
        (config.CHRONOS_FINAL_CONTEXT["with covariates"], True),
    ]


def test_frozen_context_matches_the_2015_choice_in_results_csv():
    """config.CHRONOS_FINAL_CONTEXT is what choose_context picks from the 2015 tuning rows."""
    from jena_forecast.foundation import choose_context

    results = pd.read_csv(ROOT / "reports" / "results.csv")
    rows = results[(pd.to_datetime(results["period_start"]) == config.VAL_START)
                   & (pd.to_datetime(results["period_end"]) == config.VAL_END)
                   & (results["origin_step"] == config.TUNING_ORIGIN_STEP)]
    best, overall = choose_context(rows)
    assert dict(zip(best["variant"], best["context_length"])) == config.CHRONOS_FINAL_CONTEXT
    primary = "with covariates" if "+cov" in overall else "univariate"
    assert primary == config.CHRONOS_FINAL_PRIMARY


def test_final_settings_are_frozen():
    """The settings of the 2016 run, fixed before it was run (commit "freeze final settings")."""
    assert config.FINAL_ORIGIN_STEP == 24
    assert config.ES_FIT_END_FOR_TEST == config.VAL_END
    assert config.FINAL_EXAMPLE_ORIGIN == pd.Timestamp("2016-07-04 00:00")
    assert config.CHRONOS_FINAL_CONTEXT == {"univariate": 2048, "with covariates": 2048}
    assert config.CHRONOS_FINAL_PRIMARY == "univariate"
    assert config.LGBM_STOPPING_FOR_TEST == (config.VAL_START, config.VAL_END)
    assert config.RPT_CONTEXT_SIZE == 2000


def test_final_models_are_all_models(monkeypatch):
    module = load()
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=5), config.TEST_START + pd.Timedelta(days=1), freq="h")
    hourly = pd.DataFrame({T: 1.0}, index=idx)
    models = module.final_models(hourly, rpt=True, pipeline=FakePipeline(), regressor=object())
    names = [m.name for m in models]
    assert names[:5] == ["Naive", "SeasonalNaive(m=24)", "SES", "Holt(damped)", "HoltWinters(m=24)"]
    lgbm = next(m for m in models if isinstance(m, LightGBMDirect))
    assert lgbm.early_stopping_data.index.min() == config.VAL_START  # 2015, right after training
    assert lgbm.early_stopping_data.index.max() == config.VAL_END
    assert sum(isinstance(m, Chronos2) for m in models) == 2
    assert isinstance(models[-1], RPT1Direct)
    assert [m.name for m in module.final_models(hourly, chronos=False)] == names[:6]


def test_run_all_seeds_first(monkeypatch):
    module = load()
    order = []
    monkeypatch.setattr(module, "set_seeds", lambda: order.append("seed"))
    monkeypatch.setattr(module, "run_script", lambda name: order.append(name) or 0)
    monkeypatch.setattr(module, "final_run", lambda **kw: order.append("final"))
    module.main(["--skip-tuning"])
    assert order[0] == "seed"


# Scenario: Full reproduction (final step on synthetic data)
@pytest.mark.slow
def test_final_run_writes_2016_results_forecasts_and_report(tmp_path, monkeypatch):
    module = load()
    test_end = config.TEST_START + pd.Timedelta(days=21) - pd.Timedelta(hours=1)
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=60) + pd.Timedelta(hours=1), test_end, freq="h")
    rng = np.random.default_rng(config.SEED)
    n = len(idx)
    hourly = pd.DataFrame({
        T: 8 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.5, n),
        **{c: rng.normal(50, 5, n) for c in {*config.FEATURE_COVARIATES.values(), *config.CHRONOS_COVARIATES}},
        IMPUTED_COLUMN: False,
    }, index=idx)
    data = tmp_path / "hourly.parquet"
    hourly.to_parquet(data)
    tuning_rows().to_csv(tmp_path / "results.csv", index=False)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "TEST_END", test_end)
    monkeypatch.setattr(config, "LGBM_STOPPING_FOR_TEST", (config.VAL_START, config.VAL_START + pd.Timedelta(days=20)))
    monkeypatch.setattr(config, "LGBM_PARAMS", {"objective": "regression", "n_estimators": 50})
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "TEST_BACKTEST_CSV", tmp_path / "results" / "test.csv")
    monkeypatch.setattr(config, "TEST_BACKTEST_REPORT", tmp_path / "test.md")
    real_run_script = module.run_script
    monkeypatch.setattr(module, "run_script", lambda name: real_run_script(name) if name == "final_report" else 0)
    monkeypatch.setattr(config, "FINAL_EXAMPLE_ORIGIN", config.TEST_START + pd.Timedelta(days=7))
    for name in ("RESULTS_FINAL_CSV", "FINAL_REPORT", "RPT_FINAL_RESULTS_CSV"):
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    for name in ("DM_TESTS_CSV", "ES_PARAMS_TEST_CSV", "EXAMPLE_WEEK_PATHS", "RPT_EXAMPLE_WEEK_PATHS"):
        monkeypatch.setattr(config, name, tmp_path / "results" / getattr(config, name).name)
    for name in ("FIG_RESULTS_BY_HORIZON", "FIG_EXAMPLE_WEEK"):
        monkeypatch.setattr(config, name, tmp_path / "figures" / getattr(config, name).name)

    assert module.main(["--skip-tuning"], pipeline=FakePipeline()) == 0
    out = pd.read_csv(tmp_path / "results.csv")
    final = out[out["period_start"] == str(config.TEST_START)]
    expected = {"Naive", "SeasonalNaive(m=24)", "SES", "Holt(damped)", "HoltWinters(m=24)", "LightGBM",
                "Chronos2(ctx=2048)", "Chronos2+cov(ctx=2048)"}
    assert set(final["model"]) == expected
    assert (final["origin_step"] == config.FINAL_ORIGIN_STEP).all()
    assert len(out[out["period_start"] == str(config.VAL_START)]) == len(tuning_rows())  # 2015 rows kept
    saved = {pd.read_parquet(f)["model"].iloc[0] for f in config.FORECASTS_DIR.glob("2016*.parquet")}
    assert saved == expected
    assert "Final evaluation (2016)" in (tmp_path / "test.md").read_text(encoding="utf-8")
    params = pd.read_csv(config.ES_PARAMS_TEST_CSV)
    assert set(params["model"]) == {"SES", "Holt(damped)", "HoltWinters(m=24)"}
    assert (pd.to_datetime(params["fit_end"]) == config.VAL_END).all()
    paths = pd.read_parquet(config.EXAMPLE_WEEK_PATHS)
    assert set(paths["model"]) == expected and (paths["origin"] == config.FINAL_EXAMPLE_ORIGIN).all()
    assert set(pd.read_csv(config.RESULTS_FINAL_CSV)["model"]) == expected
    assert len(pd.read_csv(config.DM_TESTS_CSV)) == len(config.DM_VERSUS) * len(config.DM_HORIZONS)
    assert config.FIG_RESULTS_BY_HORIZON.exists() and config.FIG_EXAMPLE_WEEK.exists()
