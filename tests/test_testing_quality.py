"""Tests for the testing-and-quality spec itself: traceability, seeds, pinned versions,
the default-suite time limit and the dashboard's network setting."""

import ast
import random
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import default_suite_too_slow
from jena_forecast import config
from jena_forecast.baselines import all_baselines
from jena_forecast.data import IMPUTED_COLUMN
from jena_forecast.foundation import Chronos2, RPT1Direct
from jena_forecast.seeds import set_seeds

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements.lock.txt"


def spec_requirements():
    for spec in sorted((ROOT / "openspec" / "specs").glob("*/spec.md")):
        for name in re.findall(r"^### Requirement: (.+?)\s*$", spec.read_text(encoding="utf-8"), re.M):
            yield spec.parent.name, name


# --- Requirement: Tests for every capability ------------------------------------------
def test_every_spec_requirement_has_a_labelled_test():
    """Each requirement of every spec is named in a test file as "Requirement: <name>"."""
    tests = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py"))
    missing = [f"{spec}: {name}" for spec, name in spec_requirements() if f"Requirement: {name}" not in tests]
    assert not missing, missing
    assert len(list(spec_requirements())) >= 40


def test_slow_tests_are_skipped_by_default():
    addopts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]["addopts"]
    assert '-m "not slow"' in addopts


# Scenario: Default suite is fast
def test_default_suite_time_rule():
    limit = config.DEFAULT_SUITE_SECONDS
    assert limit == 120
    assert default_suite_too_slow("not slow", limit + 1)
    assert not default_suite_too_slow("not slow", limit - 1)
    assert not default_suite_too_slow("slow", 10 * limit)  # the slow suite has no limit
    assert not default_suite_too_slow("", 10 * limit)  # neither has an explicit `-m ""` run


# --- Requirement: Fixed seeds -----------------------------------------------------------
def test_set_seeds_makes_random_and_numpy_repeatable():
    set_seeds()
    a = (random.random(), np.random.rand(3))
    random.random(), np.random.rand(5)  # move the generators on
    set_seeds()
    b = (random.random(), np.random.rand(3))
    assert a[0] == b[0] and np.array_equal(a[1], b[1])
    set_seeds(7)
    assert random.random() != a[0]


def test_set_seeds_seeds_torch_when_loaded():
    torch = pytest.importorskip("torch")
    set_seeds()
    a = torch.rand(3)
    set_seeds()
    assert torch.equal(a, torch.rand(3))
    assert "torch" in sys.modules


def test_models_seed_when_fitted(monkeypatch):
    import jena_forecast.foundation as foundation

    calls = []
    monkeypatch.setattr(foundation, "set_seeds", lambda: calls.append(1))
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=20), config.TRAIN_END, freq="h")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    cov = pd.DataFrame({c: 1.0 for c in (*config.FEATURE_COVARIATES.values(),)}, index=idx)
    cov[IMPUTED_COLUMN] = False
    Chronos2(512, pipeline=object()).fit(y)
    RPT1Direct(regressor=object()).fit(y, cov)
    assert len(calls) == 2


def test_every_script_seeds_first():
    for path in sorted((ROOT / "scripts").glob("*.py")):
        if path.name == "download_data.py":  # downloads only, nothing random
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        body = main.body[1:] if ast.get_docstring(main) else main.body  # a docstring may come first
        first = body[0]
        assert (isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
                and getattr(first.value.func, "id", "") == "set_seeds"), path.name


def test_lightgbm_uses_the_config_seed():
    from jena_forecast.foundation import LightGBMDirect

    src = Path(sys.modules[LightGBMDirect.__module__].__file__).read_text(encoding="utf-8")
    assert "random_state=config.SEED" in src and config.SEED == 42


# Scenario: Same result twice
@pytest.mark.parametrize("make", all_baselines(), ids=lambda m: m.name)
def test_baselines_give_identical_forecasts_twice(make):
    idx = pd.date_range(config.TRAIN_END - pd.Timedelta(days=30), config.TRAIN_END, freq="h")
    rng = np.random.default_rng(config.SEED)
    y = pd.Series(10 + 5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 1, len(idx)), index=idx)
    runs = []
    for _ in range(2):
        model = type(make)()
        model.fit(y)
        runs.append(model.predict(y, 168))
    np.testing.assert_array_equal(runs[0].median, runs[1].median)
    if runs[0].has_intervals:
        np.testing.assert_array_equal(runs[0].q10, runs[1].q10)


# --- Requirement: Pinned versions ---------------------------------------------------------
# Scenario: Lock file exists
def test_lock_file_pins_every_requirement():
    assert LOCK.exists(), "create it with: pip freeze --exclude-editable > requirements.lock.txt"
    lines = [l.strip() for l in LOCK.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    assert all("==" in l or " @ " in l for l in lines), [l for l in lines if "==" not in l and " @ " not in l]
    pinned = {re.split(r"==| @ ", l)[0].strip().lower().replace("_", "-") for l in lines}
    wanted = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            wanted.append(re.split(r"[<>=!~\[ @;]", line)[0].lower().replace("_", "-"))
    assert set(wanted) <= pinned, set(wanted) - pinned


@pytest.mark.slow
def test_lock_file_matches_the_project_venv():
    """In the project's .venv, every installed package is in the lock file with its version."""
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        pytest.skip("not running in the project .venv")
    text = LOCK.read_text(encoding="utf-8").lower().replace("_", "-")
    for dist in metadata.distributions():
        name = dist.metadata["Name"].lower().replace("_", "-")
        if name in ("jena-forecast",):  # the project itself (editable install)
            continue
        assert f"{name}==" in text or f"{name} @ " in text, name


# --- Dashboard network setting -----------------------------------------------------------
def test_dashboard_is_only_served_on_localhost():
    settings = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["server"]["address"] == "localhost"
    assert settings["browser"]["gatherUsageStats"] is False
