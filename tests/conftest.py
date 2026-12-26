"""Shared test setup."""

import pytest

from jena_forecast import config


@pytest.fixture(autouse=True)
def _forecasts_to_tmp(tmp_path_factory, monkeypatch):
    """Scripts save forecast files; keep tests from writing into reports/forecasts/."""
    monkeypatch.setattr(config, "FORECASTS_DIR", tmp_path_factory.mktemp("forecasts"))
