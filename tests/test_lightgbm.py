"""Tests for the LightGBM benchmark (spec: foundation-models, "LightGBM benchmark").

Small synthetic data and few trees keep these fast.
"""

import importlib.util
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.backtest import backtest, rolling_forecasts
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.features import (
    TARGET_TIME_COLUMN,
    build_features,
    feature_columns,
    feature_table,
    history_hours_needed,
    origin_features,
)
from jena_forecast.foundation import LightGBMDirect
from jena_forecast.models import Forecast

T = config.TARGET_COLUMN
COV = list(config.FEATURE_COVARIATES.values())
H = config.HORIZONS
FAST = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 15,
        "min_child_samples": 20, "n_estimators": 300}
END = config.VAL_START + pd.Timedelta(days=14) - pd.Timedelta(hours=1)
SHORT_END = config.VAL_START + pd.Timedelta(days=2) - pd.Timedelta(hours=1)  # backtest tests


def frame(start_days=45, end=END, seed=config.SEED):
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=start_days) + pd.Timedelta(hours=1),
                        end, freq="h")
    rng = np.random.default_rng(seed)
    n = len(idx)
    rh = 70 + 10 * rng.standard_normal(n)
    temp = 8 + 5 * np.sin(2 * np.pi * idx.hour / 24) - 0.1 * (rh - 70) + rng.normal(0, 0.5, n)
    return pd.DataFrame({T: temp, COV[0]: rh, COV[1]: 1000 + rng.normal(0, 5, n),
                         COV[2]: np.abs(rng.normal(2, 1, n)), IMPUTED_COLUMN: False}, index=idx)


def fitted(df=None, **kwargs):
    df = frame() if df is None else df
    model = LightGBMDirect(df.loc[config.VAL_START:], params=FAST, **kwargs)
    train = df.loc[: config.TRAIN_END]
    return model.fit(train[T], train[list(model.covariates)]), df


@pytest.fixture(scope="module")
def model_and_data():
    return fitted()


# --- Requirement: LightGBM benchmark -----------------------------------------
def test_one_regressor_per_horizon(model_and_data):
    model, _ = model_and_data
    assert set(model.models) == set(H)
    assert all(isinstance(m, lgb.LGBMRegressor) for m in model.models.values())


# Scenario: Same features as RPT-1
@pytest.mark.parametrize("h", H)
def test_features_are_the_shared_feature_table_columns(model_and_data, h):
    model, df = model_and_data
    expected = feature_columns(feature_table(df.loc[: config.TRAIN_END], h))
    assert model.feature_names_[h] == expected
    assert model.models[h].booster_.feature_name() == expected
    assert TARGET_TIME_COLUMN not in expected and "target" not in expected


def test_training_uses_training_targets_and_early_stopping_uses_2015(monkeypatch):
    seen = []
    real_fit = lgb.LGBMRegressor.fit

    def spy(self, X, y, eval_X=None, eval_y=None, **kw):
        seen.append((X.index, eval_X.index))
        return real_fit(self, X, y, eval_X=eval_X, eval_y=eval_y, **kw)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    fitted()
    assert len(seen) == len(H)
    for (train_origins, val_origins), h in zip(seen, H):
        step = pd.Timedelta(hours=h)
        assert (train_origins + step).max() <= config.TRAIN_END  # targets inside training
        val_targets = val_origins + step
        assert val_targets.min() == config.VAL_START and val_targets.max() <= END


def test_early_stopping_chooses_the_number_of_trees(model_and_data):
    model, _ = model_and_data
    for h, m in model.models.items():
        assert 1 <= model.best_iteration_[h] <= FAST["n_estimators"]
        assert model.best_iteration_[h] == m.best_iteration_
    assert config.LGBM_EARLY_STOPPING_ROUNDS > 0


def test_fixed_seed_gives_identical_forecasts(model_and_data):
    model, df = model_and_data
    again, _ = fitted(df)
    hist = df.loc[: config.VAL_START]
    a = model.predict(hist[T], 168, hist[list(model.covariates)])
    b = again.predict(hist[T], 168, hist[list(model.covariates)])
    np.testing.assert_array_equal(a.median, b.median)
    assert model.models[1].get_params()["random_state"] == config.SEED


def test_imputed_targets_are_not_trained_on(monkeypatch):
    df = frame()
    flagged = df.index[(df.index <= config.TRAIN_END)][-300:-200]
    df.loc[flagged, IMPUTED_COLUMN] = True
    seen = []
    real_fit = lgb.LGBMRegressor.fit

    def spy(self, X, y, **kw):
        seen.append(X.index)
        return real_fit(self, X, y, **kw)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    fitted(df)
    for origins, h in zip(seen, H):
        assert not (origins + pd.Timedelta(hours=h)).isin(flagged).any()


def test_early_stopping_data_must_not_reach_2016():
    df = frame(end=config.TEST_START + pd.Timedelta(hours=5))
    with pytest.raises(ValueError):
        LightGBMDirect(df.loc[config.VAL_START :])


def test_early_stopping_data_must_follow_training():
    df = frame()
    model = LightGBMDirect(df.loc[config.VAL_START + pd.Timedelta(days=1):], params=FAST)
    train = df.loc[: config.TRAIN_END]
    with pytest.raises(ValueError):
        model.fit(train[T], train[list(model.covariates)])


# Held-out early stopping (2015 runs): window at the end of the training period
HELD_OUT = (config.TRAIN_END - pd.Timedelta(days=10) + pd.Timedelta(hours=1), config.TRAIN_END)


def fitted_held_out(df=None, **kwargs):
    df = frame() if df is None else df
    model = LightGBMDirect(df.loc[HELD_OUT[0] : HELD_OUT[1]], params=FAST, **kwargs)
    train = df.loc[: config.TRAIN_END]
    return model.fit(train[T], train[list(model.covariates)]), df


def test_config_early_stopping_windows():
    start, end = config.LGBM_STOPPING_FOR_VAL
    assert start == pd.Timestamp("2014-07-01 00:00") and end == config.TRAIN_END
    assert config.LGBM_STOPPING_FOR_TEST == (config.VAL_START, config.VAL_END)


def test_held_out_stops_on_the_window_then_refits_on_all_training(monkeypatch):
    seen = []
    real_fit = lgb.LGBMRegressor.fit

    def spy(self, X, y, eval_X=None, eval_y=None, **kw):
        seen.append((X.index, None if eval_X is None else eval_X.index, self.n_estimators))
        return real_fit(self, X, y, eval_X=eval_X, eval_y=eval_y, **kw)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    model, df = fitted_held_out()
    assert model.held_out_ and len(seen) == 2 * len(H)
    for i, h in enumerate(H):
        step = pd.Timedelta(hours=h)
        (fit_o, val_o, _), (refit_o, refit_val, n_trees) = seen[2 * i], seen[2 * i + 1]
        assert (fit_o + step).max() < HELD_OUT[0]  # trees fitted before the window
        assert (val_o + step).min() == HELD_OUT[0] and (val_o + step).max() == config.TRAIN_END
        assert refit_val is None  # refit without early stopping ...
        assert refit_o.equals(feature_table(df.loc[: config.TRAIN_END], h).index)  # ... on all training
        assert n_trees == model.best_iteration_[h] == model.models[h].n_estimators
        assert 1 <= n_trees <= FAST["n_estimators"]


def test_held_out_ignores_everything_after_training():
    model, df = fitted_held_out()
    changed = df.copy()
    changed.loc[changed.index > config.TRAIN_END, [T, *COV]] += 25.0
    again, _ = fitted_held_out(changed)
    hist = df.loc[: config.VAL_START]
    a = model.predict(hist[T], 168, hist[list(model.covariates)])
    b = again.predict(hist[T], 168, hist[list(model.covariates)])
    np.testing.assert_array_equal(a.median, b.median)
    assert model.best_iteration_ == again.best_iteration_


def test_held_out_window_must_leave_training_data_before_it():
    df = frame()
    model = LightGBMDirect(df.loc[: config.TRAIN_END], params=FAST)
    train = df.loc[: config.TRAIN_END]
    with pytest.raises(ValueError, match="held-out"):
        model.fit(train[T], train[list(model.covariates)])


def test_window_straddling_the_training_end_is_refused():
    df = frame()
    model = LightGBMDirect(df.loc[HELD_OUT[0] : config.VAL_START + pd.Timedelta(days=2)], params=FAST)
    train = df.loc[: config.TRAIN_END]
    with pytest.raises(ValueError, match="right after"):
        model.fit(train[T], train[list(model.covariates)])


# --- Forecasting at an origin ------------------------------------------------
def test_forecast_only_at_trained_horizons(model_and_data):
    model, df = model_and_data
    hist = df.loc[: config.VAL_START]
    fc = model.predict(hist[T], 168, hist[list(model.covariates)])
    assert isinstance(fc, Forecast) and not fc.has_intervals
    forecast_at = set(np.flatnonzero(~np.isnan(fc.median)) + 1)
    assert forecast_at == set(H)


@pytest.mark.parametrize("h", H)
def test_origin_forecast_equals_feature_table_prediction(model_and_data, h):
    model, df = model_and_data
    table = feature_table(df, h)
    cols = model.feature_names_[h]
    for origin in table.index[-200::37]:
        hist = df.loc[:origin]
        fc = model.predict(hist[T], max(H), hist[list(model.covariates)])
        expected = model.models[h].predict(table.loc[[origin], cols])[0]
        assert fc.median[h - 1] == pytest.approx(expected, abs=1e-9)


def test_forecast_uses_nothing_after_the_origin(model_and_data):
    model, df = model_and_data
    origin = config.VAL_START + pd.Timedelta(days=3)
    hist = df.loc[:origin]
    a = model.predict(hist[T], 168, hist[list(model.covariates)])
    changed = df.copy()
    changed.loc[changed.index > origin, [T, *COV]] = 999.0
    hist2 = changed.loc[:origin]
    b = model.predict(hist2[T], 168, hist2[list(model.covariates)])
    np.testing.assert_array_equal(a.median, b.median)


def test_predict_refusals(model_and_data):
    model, df = model_and_data
    hist = df.loc[: config.VAL_START]
    with pytest.raises(RuntimeError):
        LightGBMDirect(df.loc[config.VAL_START:]).predict(hist[T], 1, hist[list(model.covariates)])
    with pytest.raises(ValueError):
        model.predict(hist[T], 1)  # no covariates
    short = hist.iloc[-(history_hours_needed() - 1):]
    with pytest.raises(ValueError):
        model.predict(short[T], 1, short[list(model.covariates)])


@pytest.mark.slow
def test_backtest_end_to_end():
    df = frame()
    model = LightGBMDirect(df.loc[config.VAL_START:], params=FAST)
    results, fc = backtest([model], df.loc[:SHORT_END], config.VAL_START, SHORT_END)
    n_hours = len(pd.date_range(config.VAL_START, SHORT_END, freq="h"))
    assert (results["n_origins"] == n_hours).all()
    assert results["coverage"].isna().all()  # point-only
    assert results["mae"].lt(3).all()  # learnt the synthetic daily cycle


def test_backtest_refuses_a_missing_forecast_at_a_scored_horizon():
    df = frame()
    model = LightGBMDirect(df.loc[config.VAL_START:], horizons=(1, 24), params=FAST)
    with pytest.raises(ValueError, match="horizon 168"):
        rolling_forecasts(model, df[T], config.VAL_START, END,
                          covariates=df[list(model.covariates)])


# --- Fast origin features ----------------------------------------------------
@pytest.mark.parametrize("h", H)
def test_origin_features_equal_build_features(h):
    df = frame()
    full = build_features(df, h)
    for i in range(0, len(df), 97):
        fast = origin_features(df.iloc[: i + 1], h)
        assert list(fast.columns) == list(full.columns)
        pd.testing.assert_frame_equal(fast, full.iloc[[i]], check_dtype=False, check_freq=False, atol=1e-9)


def test_history_hours_needed_is_enough_and_minimal():
    n = history_hours_needed()
    df = frame()
    assert build_features(df.iloc[:n], 24).iloc[-1].notna().all()
    assert build_features(df.iloc[: n - 1], 24).iloc[-1].isna().any()


# --- Script ------------------------------------------------------------------
@pytest.mark.slow
def test_run_lightgbm_script(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    frame(end=SHORT_END).to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "VAL_END", SHORT_END)
    monkeypatch.setattr(config, "LGBM_STOPPING_FOR_VAL", HELD_OUT)
    monkeypatch.setattr(config, "LGBM_PARAMS", FAST)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "LGBM_VAL_CSV", tmp_path / "results" / "lgbm.csv")
    monkeypatch.setattr(config, "LGBM_VAL_REPORT", tmp_path / "lgbm.md")
    monkeypatch.setattr(config, "RESULTS_CSV", tmp_path / "results.csv")

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_lightgbm.py"
    spec = importlib.util.spec_from_file_location("run_lightgbm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main() == 0
    saved = {pd.read_parquet(f)["model"].iloc[0]: f for f in config.FORECASTS_DIR.glob("*.parquet")}
    assert set(saved) == {"Naive", "SeasonalNaive(m=24)", "LightGBM"}  # one forecast file per model (evaluation spec)
    out = pd.read_csv(tmp_path / "results.csv")
    assert set(out["model"]) == {"Naive", "SeasonalNaive(m=24)", "LightGBM"}
    text = (tmp_path / "lgbm.md").read_text(encoding="utf-8")
    assert "early stopping" in text and HELD_OUT[0].strftime("%Y-%m-%d") in text
