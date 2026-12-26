"""Tests for jena_forecast.foundation (spec: foundation-models, Chronos-2 part).

The model is replaced by a fake pipeline, so these tests run offline and fast. The
check with the real amazon/chronos-2 weights is marked slow (`pytest -m slow`).
"""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config, foundation
from jena_forecast.backtest import backtest, rolling_forecasts
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.foundation import Chronos2, choose_context, chronos_grid, quantile_levels
from jena_forecast.models import Forecast, Forecaster

T = config.TARGET_COLUMN
COV = config.CHRONOS_COVARIATES
START = config.VAL_START
END = config.VAL_START + pd.Timedelta(days=21) - pd.Timedelta(hours=1)


class FakePipeline:
    """Records every input; forecasts the last value, with q10/q90 at -/+ spread.

    `crossed=True` returns the quantiles in the wrong order to test the sorting.
    """

    def __init__(self, spread=1.0, crossed=False):
        self.inputs = []
        self.spread = spread
        self.crossed = crossed
        self.levels = None

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.inputs.extend(inputs)
        self.levels = list(quantile_levels)
        last = float(inputs[0]["target"][-1])
        d = -self.spread if self.crossed else self.spread
        q = np.stack([np.full(prediction_length, last + k * d) for k in (-1, 0, 1)], axis=-1)
        q = q[None].astype(np.float32)  # (1 target, horizon, 3), like the real output
        return [q], [q[..., 1]]


def frame(end=END):
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=30), end, freq="h")
    rng = np.random.default_rng(config.SEED)
    n = len(idx)
    df = pd.DataFrame({T: 10 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 1, n)},
                      index=idx)
    for k, c in enumerate(COV):
        df[c] = np.arange(n, dtype=float) + 1000 * (k + 1)  # value encodes its position
    df[IMPUTED_COLUMN] = False
    return df


# --- Requirement: Chronos-2 univariate ---------------------------------------
def test_chronos_implements_the_interface_and_spec_model():
    assert isinstance(Chronos2(512), Forecaster)
    assert config.CHRONOS_MODEL_ID == "amazon/chronos-2"


# Scenario: Context ends at the origin
@pytest.mark.parametrize("ctx", [24, 100])
def test_context_ends_at_origin_with_configured_length(ctx):
    y = frame()[T]
    fake = FakePipeline()
    model = Chronos2(ctx, pipeline=fake).fit(y)
    origin = 500
    model.predict(y.iloc[: origin + 1], 24)
    target = fake.inputs[-1]["target"]
    assert len(target) == ctx
    np.testing.assert_allclose(target, y.iloc[origin - ctx + 1 : origin + 1].to_numpy(), rtol=1e-6)
    assert "past_covariates" not in fake.inputs[-1]  # univariate


def test_short_history_uses_all_of_it():
    y = frame()[T].iloc[:50]
    fake = FakePipeline()
    Chronos2(512, pipeline=fake).fit(y).predict(y, 5)
    assert len(fake.inputs[-1]["target"]) == 50


def test_backtest_passes_only_history_up_to_each_origin():
    df = frame()
    fake = FakePipeline()
    fc = rolling_forecasts(Chronos2(48, pipeline=fake), df[T], START, END, origin_step=24)
    y = df[T]
    for origin, inp in zip(fc["origin"].drop_duplicates(), fake.inputs):
        expected = y.loc[:origin].iloc[-48:].to_numpy()
        np.testing.assert_allclose(inp["target"], expected, rtol=1e-6)


# Scenario: Quantiles are ordered
@pytest.mark.parametrize("crossed", [False, True])
def test_quantiles_are_ordered(crossed):
    y = frame()[T]
    out = Chronos2(48, pipeline=FakePipeline(crossed=crossed)).fit(y).predict(y, 24)
    assert isinstance(out, Forecast) and out.has_intervals
    assert (out.q10 <= out.median).all() and (out.median <= out.q90).all()
    np.testing.assert_allclose(out.median, y.iloc[-1], rtol=1e-6)  # median = 0.5 quantile


def test_requested_quantiles_come_from_config():
    y = frame()[T]
    fake = FakePipeline()
    Chronos2(48, pipeline=fake).fit(y).predict(y, 3)
    assert fake.levels == [config.QUANTILES[0], 0.5, config.QUANTILES[1]] == quantile_levels()


def test_predict_before_fit_and_gaps_are_refused():
    y = frame()[T]
    with pytest.raises(RuntimeError):
        Chronos2(48).predict(y, 1)
    model = Chronos2(48, pipeline=FakePipeline()).fit(y)
    with pytest.raises(ValueError):
        model.predict(y.mask(y.index == y.index[-3]), 1)


# --- Requirement: Chronos-2 with past covariates -----------------------------
def test_covariates_are_humidity_pressure_and_wind():
    assert set(COV) == {"rh (%)", "p (mbar)", "wv (m/s)"}
    assert Chronos2(512, use_covariates=True).covariates == COV
    assert Chronos2(512).covariates == ()


# Scenario: No future covariates
def test_covariates_end_at_the_origin_in_the_backtest():
    df = frame()
    fake = FakePipeline()
    model = Chronos2(72, use_covariates=True, pipeline=fake)
    fc = rolling_forecasts(model, df[T], START, END, origin_step=24, covariates=df[list(COV)])
    origins = list(fc["origin"].drop_duplicates())
    assert len(fake.inputs) == len(origins)
    for origin, inp in zip(origins, fake.inputs):
        assert set(inp["past_covariates"]) == set(COV)
        for c in COV:
            values = inp["past_covariates"][c]
            assert len(values) == len(inp["target"]) == 72
            # the column encodes its own position: the last value is the origin's
            np.testing.assert_allclose(values, df[c].loc[:origin].iloc[-72:].to_numpy(), rtol=1e-6)
            assert values[-1] == pytest.approx(df.loc[origin, c])


def test_covariates_after_origin_do_not_change_the_forecast():
    df = frame()
    origin = 600
    hist = df.iloc[: origin + 1]
    model = Chronos2(72, use_covariates=True, pipeline=FakePipeline()).fit(df[T])
    a = model.predict(hist[T], 24, past_covariates=hist[list(COV)])
    changed = df.copy()
    changed.iloc[origin + 1 :, :3] = 999.0
    hist2 = changed.iloc[: origin + 1]
    b = model.predict(hist2[T], 24, past_covariates=hist2[list(COV)])
    np.testing.assert_allclose(a.median, b.median)


def test_misaligned_or_missing_covariates_are_refused():
    df = frame()
    model = Chronos2(48, use_covariates=True, pipeline=FakePipeline()).fit(df[T])
    with pytest.raises(ValueError):
        model.predict(df[T], 1)  # no covariates
    with pytest.raises(ValueError):  # covariates reaching past the origin
        model.predict(df[T].iloc[:-5], 1, past_covariates=df[list(COV)])
    with pytest.raises(ValueError):
        rolling_forecasts(model, df[T], START, END, origin_step=24)


def test_backtest_gives_covariates_only_to_models_that_declare_them():
    df = frame()
    uni, cov = FakePipeline(), FakePipeline()
    backtest([Chronos2(48, pipeline=uni), Chronos2(48, use_covariates=True, pipeline=cov)],
             df, START, END, origin_step=168)
    assert all("past_covariates" not in i for i in uni.inputs)
    assert all("past_covariates" in i for i in cov.inputs)


# --- Requirement: Context length ---------------------------------------------
def test_at_least_three_context_lengths_in_the_grid():
    lengths = config.CHRONOS_CONTEXT_LENGTHS
    assert len(set(lengths)) >= 3 and set(lengths) == {512, 2048, 8192}
    grid = chronos_grid(FakePipeline())
    assert len(grid) == 2 * len(lengths) and len({m.name for m in grid}) == len(grid)


def _tuning_results():
    rows = []
    for name, rmse24 in [("Chronos2(ctx=512)", 3.0), ("Chronos2(ctx=2048)", 2.5),
                         ("Chronos2(ctx=8192)", 2.7), ("Chronos2+cov(ctx=512)", 2.4),
                         ("Chronos2+cov(ctx=2048)", 2.6), ("Chronos2+cov(ctx=8192)", 2.4)]:
        rows.append({"model": name, "horizon": 24, "rmse": rmse24, "mae": rmse24 * 0.8})
        rows.append({"model": name, "horizon": 1, "rmse": 9 - rmse24, "mae": 1.0})  # ignored
    rows.append({"model": "Naive", "horizon": 24, "rmse": 0.1, "mae": 0.1})  # not a candidate
    return pd.DataFrame(rows)


def test_choose_context_by_24h_rmse_per_variant():
    best, overall = choose_context(_tuning_results())
    by_variant = best.set_index("variant")
    assert by_variant.loc["univariate", "context_length"] == 2048
    # 512 and 8192 tie with covariates: the shorter (cheaper) context wins
    assert by_variant.loc["with covariates", "context_length"] == 512
    assert overall == "Chronos2+cov(ctx=512)"
    assert config.CHRONOS_SELECTION_HORIZON == 24


# Scenario: Tuned on validation only
def test_tuning_run_cannot_touch_the_test_year():
    fake = FakePipeline()
    with pytest.raises(ValueError):
        backtest(chronos_grid(fake), frame(), START, config.TEST_START, origin_step=168)
    assert fake.inputs == []


# --- Requirement: Device handling --------------------------------------------
@pytest.mark.slow  # imports torch
def test_cpu_fallback_is_logged(monkeypatch, caplog):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with caplog.at_level(logging.INFO, logger="jena_forecast.foundation"):
        assert foundation.select_device() == "cpu"
    assert "CPU" in caplog.text


@pytest.mark.slow
def test_pipeline_is_loaded_once_and_shared(monkeypatch):
    import chronos

    calls = []

    class Loader:
        @staticmethod
        def from_pretrained(model_id, device_map):
            calls.append((model_id, device_map))
            return FakePipeline()

    monkeypatch.setattr(chronos, "Chronos2Pipeline", Loader)
    monkeypatch.setattr(foundation, "_PIPELINES", {})
    a = foundation.load_pipeline(device="cpu")
    b = foundation.load_pipeline(device="cpu")
    assert a is b and calls == [(config.CHRONOS_MODEL_ID, "cpu")]


# --- Script ------------------------------------------------------------------
def test_run_chronos_tuning_script(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    frame().to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "VAL_END", END)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "CHRONOS_TUNING_CSV", tmp_path / "results" / "tune.csv")
    monkeypatch.setattr(config, "CHRONOS_TUNING_REPORT", tmp_path / "tune.md")
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_chronos_tuning.py"
    spec = importlib.util.spec_from_file_location("run_chronos_tuning", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main(pipeline=FakePipeline()) == 0
    saved = {pd.read_parquet(f)["model"].iloc[0]: f for f in config.FORECASTS_DIR.glob("*.parquet")}
    assert set(saved) == set(pd.read_csv(config.RESULTS_CSV)["model"])  # one forecast file per model (evaluation spec)
    out = pd.read_csv(tmp_path / "results.csv")
    assert out["model"].nunique() == 2 + 2 * len(config.CHRONOS_CONTEXT_LENGTHS)
    assert (out["origin_step"] == config.TUNING_ORIGIN_STEP).all()
    assert "Selected context length" in (tmp_path / "tune.md").read_text(encoding="utf-8")


# --- Real model (opt-in) -----------------------------------------------------
@pytest.mark.slow  # loads the real amazon/chronos-2 weights
def test_real_chronos2_forecast_is_ordered_and_plausible():
    y = frame()[T]
    out = Chronos2(512).fit(y).predict(y, 24)
    assert (out.q10 <= out.median).all() and (out.median <= out.q90).all()
    assert np.abs(out.median - y.iloc[-24:].mean()).max() < 15


@pytest.mark.slow  # imports torch
def test_fit_sets_the_torch_seed():
    import torch

    torch.manual_seed(0)
    Chronos2(48, pipeline=FakePipeline()).fit(frame()[T])
    assert torch.initial_seed() == config.SEED
