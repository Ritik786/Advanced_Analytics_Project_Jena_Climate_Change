"""Tests for SAP RPT-1-OSS (spec: foundation-models, "SAP RPT-1-OSS regression").

The regressor is replaced by a fake, so these run offline without the gated
checkpoint. The real model runs in notebooks/rpt1_colab.ipynb on a GPU.
"""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jena_forecast import config
from jena_forecast.backtest import backtest
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.features import TARGET_TIME_COLUMN, feature_columns, feature_table
from jena_forecast.foundation import LightGBMDirect, RPT1Direct, predict_rows
from jena_forecast.models import Forecast, Forecaster

T = config.TARGET_COLUMN
COV = list(config.FEATURE_COVARIATES.values())
H = config.HORIZONS
END = config.VAL_START + pd.Timedelta(days=14) - pd.Timedelta(hours=1)
NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "rpt1_colab.ipynb"


class FakeRegressor:
    """Records each in-context fit and query; predicts the context's mean target plus a
    small amount per row (so rows differ). Like sap_rpt_oss, it squeezes the output
    and concatenates it, which fails on a single row."""

    def __init__(self):
        self.fits = []
        self.queries = []

    def fit(self, X, y):
        self.fits.append((X.copy(), y.copy()))
        self._mean = float(y.mean())
        return self

    def predict(self, X):
        self.queries.append(X.copy())
        out = (self._mean + 1e-3 * X.sum(axis=1)).to_numpy().reshape(-1, 1).squeeze()
        return np.concatenate([out])  # zero-dimensional for one row -> ValueError, as in the library


def frame(end=END):
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=40) + pd.Timedelta(hours=1), end,
                        freq="h")
    rng = np.random.default_rng(config.SEED)
    n = len(idx)
    return pd.DataFrame({T: 8 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.5, n),
                         COV[0]: 70 + rng.normal(0, 5, n), COV[1]: 1000 + rng.normal(0, 5, n),
                         COV[2]: np.abs(rng.normal(2, 1, n)), IMPUTED_COLUMN: False}, index=idx)


def fitted(context_size=200, df=None):
    df = frame() if df is None else df
    model = RPT1Direct(context_size=context_size, regressor=FakeRegressor())
    train = df.loc[: config.TRAIN_END]
    return model.fit(train[T], train[list(model.covariates)]), df


def predict_at(model, df, origin, horizon=max(H)):
    hist = df.loc[:origin]
    return model.predict(hist[T], horizon, hist[list(model.covariates)])


# --- Requirement: SAP RPT-1-OSS regression -----------------------------------
def test_rpt1_implements_the_interface():
    model = RPT1Direct(regressor=FakeRegressor())
    assert isinstance(model, Forecaster)
    assert model.context_size == config.RPT_CONTEXT_SIZE == 2000  # default from the spec


def test_one_prediction_per_horizon():
    model, df = fitted()
    fc = predict_at(model, df, config.VAL_START + pd.Timedelta(days=2))
    assert isinstance(fc, Forecast) and not fc.has_intervals
    assert set(np.flatnonzero(~np.isnan(fc.median)) + 1) == set(H)
    assert len(model._regressor.fits) == len(H)  # one in-context fit per horizon


@pytest.mark.parametrize("h", H)
def test_same_feature_columns_as_lightgbm(h):
    model, df = fitted()
    train = df.loc[: config.TRAIN_END]
    lgbm = LightGBMDirect(df.loc[config.VAL_START:], horizons=(h,),
                          params={"objective": "regression", "n_estimators": 5})
    lgbm.fit(train[T], train[list(lgbm.covariates)])
    assert model.feature_names_[h] == lgbm.feature_names_[h]
    assert model.feature_names_[h] == feature_columns(feature_table(train, h))


# Scenario: Context uses past rows only
@pytest.mark.parametrize("h", H)
def test_context_rows_have_targets_at_or_before_the_origin(h):
    model, df = fitted()
    origin = config.VAL_START + pd.Timedelta(days=3, hours=5)
    predict_at(model, df, origin)
    X, y = model._regressor.fits[H.index(h)]
    target_times = X.index + pd.Timedelta(hours=h)
    assert (target_times <= origin).all()
    assert target_times.max() == origin  # the most recent known target is included
    assert len(X) == model.context_size
    expected = feature_table(df.loc[:origin], h).iloc[-model.context_size:]
    np.testing.assert_allclose(y.to_numpy(), expected["target"].to_numpy())


def test_context_skips_imputed_targets():
    df = frame()
    origin = config.VAL_START + pd.Timedelta(days=3)
    flagged = pd.date_range(origin - pd.Timedelta(hours=30), periods=10, freq="h")
    df.loc[flagged, IMPUTED_COLUMN] = True
    model, _ = fitted(df=df)
    predict_at(model, df, origin)
    for (X, _), h in zip(model._regressor.fits, H):
        assert not (X.index + pd.Timedelta(hours=h)).isin(flagged).any()
        assert len(X) == model.context_size  # refilled from earlier rows


@pytest.mark.parametrize("h", H)
def test_query_is_the_feature_row_of_the_origin(h):
    model, df = fitted()
    origin = config.VAL_START + pd.Timedelta(days=4, hours=13)
    predict_at(model, df, origin)
    query = model._regressor.queries[H.index(h)]
    cols = model.feature_names_[h]
    expected = feature_table(df, h).loc[[origin], cols]
    assert list(query.columns) == cols and TARGET_TIME_COLUMN not in query.columns
    assert len(query) == 2  # the origin row, padded with a copy
    for i in range(2):
        np.testing.assert_allclose(query.iloc[[i]].to_numpy(), expected.to_numpy(), atol=1e-9)


# --- Single-row bug in sap_rpt_oss (found on the Colab GPU run) ---------------
def test_fake_fails_on_one_row_like_the_library():
    fake = FakeRegressor().fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([0.0, 1.0]))
    with pytest.raises(ValueError, match="zero-dimensional"):
        fake.predict(pd.DataFrame({"a": [1.0]}))


def test_predict_never_calls_the_regressor_on_one_row():
    model, df = fitted()
    for k in range(3):
        fc = predict_at(model, df, config.VAL_START + pd.Timedelta(days=2, hours=k))
        assert not np.isnan(fc.median[[h - 1 for h in H]]).any()
    assert all(len(q) >= 2 for q in model._regressor.queries)


@pytest.mark.parametrize("n_rows, chunk", [(1, 256), (2, 256), (300, 256), (257, 256), (10, 3), (7, 2)])
def test_batch_predictions_equal_row_by_row(n_rows, chunk):
    rng = np.random.default_rng(config.SEED)
    X = pd.DataFrame(rng.normal(size=(n_rows, 4)), columns=list("abcd"))
    fake = FakeRegressor().fit(X, pd.Series(rng.normal(size=n_rows)))
    batch = predict_rows(fake, X, chunk=chunk)
    row_by_row = [fake.predict(pd.concat([X.iloc[[i]], X.iloc[[i]]]))[0] for i in range(n_rows)]
    assert batch.shape == (n_rows,)
    np.testing.assert_allclose(batch, row_by_row, rtol=0, atol=1e-12)
    assert all(len(q) >= 2 for q in fake.queries)  # no chunk of one row
    assert config.RPT_PREDICT_CHUNK == 256


def test_predict_rows_refuses_a_chunk_below_two():
    with pytest.raises(ValueError):
        predict_rows(FakeRegressor(), pd.DataFrame({"a": [1.0]}), chunk=1)


def test_forecast_uses_nothing_after_the_origin():
    model, df = fitted()
    origin = config.VAL_START + pd.Timedelta(days=3)
    a = predict_at(model, df, origin)
    changed = df.copy()
    changed.loc[changed.index > origin, [T, *COV]] = 999.0
    b = predict_at(model, changed, origin)
    np.testing.assert_array_equal(a.median, b.median)


def test_predict_before_fit_is_refused():
    df = frame()
    hist = df.loc[: config.VAL_START]
    model = RPT1Direct(regressor=FakeRegressor())
    with pytest.raises(RuntimeError):
        model.predict(hist[T], 1, hist[list(model.covariates)])


def test_backtest_with_168_hour_origin_step():
    df = frame()
    model = RPT1Direct(context_size=100, regressor=FakeRegressor())
    results, fc = backtest([model], df, config.VAL_START, END,
                           origin_step=config.TUNING_ORIGIN_STEP)
    assert (results["origin_step"] == 168).all()
    assert set(results["horizon"]) == set(H)
    assert ((fc["target"] >= config.VAL_START) & (fc["target"] <= END)).all()


@pytest.mark.slow  # imports sap_rpt_oss (and torch)
def test_loader_uses_the_configured_context_size(monkeypatch):
    import sap_rpt_oss

    from jena_forecast import foundation

    seen = {}

    class Recording:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(sap_rpt_oss, "SAP_RPT_OSS_Regressor", Recording)
    foundation.load_rpt_regressor(1234)
    assert seen == {"max_context_size": 1234, "bagging": 1}


# --- Script ------------------------------------------------------------------
def test_run_rpt1_script(tmp_path, monkeypatch):
    data = tmp_path / "hourly.parquet"
    frame().to_parquet(data)
    monkeypatch.setattr(config, "HOURLY_DATA_PATH", data)
    monkeypatch.setattr(config, "VAL_END", END)
    monkeypatch.setattr(config, "RPT_CONTEXT_SIZE", 100)
    monkeypatch.setattr(config, "RPT_RESULTS_CSV", tmp_path / "results_rpt1.csv")
    monkeypatch.setattr(config, "RPT_VAL_REPORT", tmp_path / "rpt1.md")

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_rpt1.py"
    spec = importlib.util.spec_from_file_location("run_rpt1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main(regressor=FakeRegressor()) == 0
    saved = {pd.read_parquet(f)["model"].iloc[0]: f for f in config.FORECASTS_DIR.glob("*.parquet")}
    assert set(saved) == {"Naive", "SeasonalNaive(m=24)", "RPT-1"}  # one forecast file per model (evaluation spec)
    out = pd.read_csv(tmp_path / "results_rpt1.csv")
    assert set(out["model"]) == {"Naive", "SeasonalNaive(m=24)", "RPT-1"}
    assert (out["origin_step"] == config.TUNING_ORIGIN_STEP).all()
    assert {"rmse", "mae", "mase", "flag"} <= set(out.columns)


# --- Colab notebook ----------------------------------------------------------
def _notebook_source(cell_type=None):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = [c for c in nb["cells"] if cell_type in (None, c["cell_type"])]
    return "\n".join("".join(c["source"]) for c in cells)


def test_notebook_contains_no_secrets():
    src = _notebook_source()
    assert not re.search(r"github_pat_\w{10,}|ghp_\w{10,}|hf_[A-Za-z0-9]{20,}", src)
    assert "getpass" in src and "userdata" in src  # tokens are asked for at runtime


def test_notebook_runs_the_pipeline_in_order():
    src = _notebook_source("code")
    steps = [config.REPO_URL.removeprefix("https://"), "requirements.txt", "sap-rpt-1-oss",
             "huggingface_hub", "download_data.py", "prepare_data.py", "run_rpt1.py",
             "results_rpt1.csv"]
    positions = [src.find(s) for s in steps]
    assert all(p >= 0 for p in positions), dict(zip(steps, positions))
    assert positions == sorted(positions)


def test_notebook_has_no_outputs():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")


# --- Leakage audit of the RPT-1 pipeline (scripts/leakage_audit.py) ------------------
def _audit_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "leakage_audit.py"
    spec = importlib.util.spec_from_file_location("leakage_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LeakyRPT(RPT1Direct):
    """Deliberately leaky: adds the next hour's target to the query row."""

    def __init__(self, data, **kw):
        super().__init__(**kw)
        self.data = data

    def predict(self, history, horizon, past_covariates=None):
        nxt = self.data[T].get(history.index[-1] + pd.Timedelta(hours=1), 0.0)
        fc = super().predict(history, horizon, past_covariates)
        return Forecast(fc.median + nxt)


def test_rpt_pipeline_audit_passes_clean_and_catches_a_leak():
    from jena_forecast.backtest import future_perturbation_audit

    audit = _audit_module()
    df = frame(end=config.VAL_START + pd.Timedelta(days=13, hours=23))
    start, end = config.VAL_START, config.VAL_START + pd.Timedelta(days=13, hours=23)
    cut = config.VAL_START + pd.Timedelta(days=7)
    make = {"clean": lambda d: [RPT1Direct(context_size=200, regressor=audit.InputDigest())],
            "leaky": lambda d: [LeakyRPT(d, context_size=200, regressor=audit.InputDigest())]}
    out = {k: future_perturbation_audit(f, df, start, end, cut, origin_step=24, tolerance=0.0)
           for k, f in make.items()}
    assert out["clean"]["passed"].all() and out["clean"]["n_compared"].iloc[0] > 0
    assert not out["leaky"]["passed"].any()


def test_input_digest_depends_on_every_value():
    audit = _audit_module()
    X = pd.DataFrame(np.arange(12.0).reshape(4, 3), columns=list("abc"))
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    base = audit.InputDigest().fit(X, y).predict(X)
    for i in range(4):
        y2 = y.copy(); y2.iloc[i] += 25
        assert not np.array_equal(audit.InputDigest().fit(X, y2).predict(X), base)
        for c in X.columns:
            X2 = X.copy(); X2.loc[i, c] += 25
            assert not np.array_equal(audit.InputDigest().fit(X2, y).predict(X), base)
            assert not np.array_equal(audit.InputDigest().fit(X, y).predict(X2)[i], base[i])
