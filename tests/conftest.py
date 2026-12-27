"""Shared test setup."""

import time

import pytest

from jena_forecast import config

_SESSION = {}


@pytest.fixture(autouse=True)
def _forecasts_to_tmp(tmp_path_factory, monkeypatch):
    """Scripts save forecast files; keep tests from writing into reports/forecasts/."""
    monkeypatch.setattr(config, "FORECASTS_DIR", tmp_path_factory.mktemp("forecasts"))


def default_suite_too_slow(markexpr: str, seconds: float, limit: float = config.DEFAULT_SUITE_SECONDS) -> bool:
    """True for a default run (`-m "not slow"`, set in pyproject.toml) that took longer than the limit."""
    return markexpr.strip() == "not slow" and seconds > limit


def pytest_sessionstart(session):
    _SESSION["start"] = time.perf_counter()


def pytest_sessionfinish(session, exitstatus):
    """Fail the default suite if it breaks the two-minute rule (testing-and-quality spec)."""
    seconds = time.perf_counter() - _SESSION.get("start", time.perf_counter())
    markexpr = session.config.getoption("markexpr") or ""
    if exitstatus == 0 and default_suite_too_slow(markexpr, seconds):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                f"Default suite took {seconds:.0f} s, over the {config.DEFAULT_SUITE_SECONDS} s limit: "
                "mark slow tests with @pytest.mark.slow.", red=True)
