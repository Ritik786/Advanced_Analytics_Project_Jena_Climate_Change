"""Tests for the data-quality report builder."""

import numpy as np
import pandas as pd

from jena_forecast import config
from jena_forecast.data import parse_raw, prepare
from jena_forecast.quality import build_report


def _synthetic_result():
    ts = pd.date_range("2014-12-31 00:10", periods=6 * 48, freq="10min")
    n = len(ts)
    raw = pd.DataFrame(
        {
            config.DATETIME_COLUMN: ts,
            config.TARGET_COLUMN: np.linspace(-5, 5, n),
            config.WIND_SPEED_COLUMN: np.full(n, 2.0),
        }
    )
    raw.loc[10, config.WIND_SPEED_COLUMN] = config.SENTINEL_VALUE
    return prepare(parse_raw(raw))


def test_report_has_all_sections():
    report = build_report(_synthetic_result())
    for heading in (
        "# Data-quality report",
        "## Summary",
        "## Raw-data issues and how they were handled",
        "## Hourly preparation",
        "## Splits",
        "## All variables",
    ):
        assert heading in report


def test_report_counts_sentinels():
    report = build_report(_synthetic_result())
    assert f"`{config.WIND_SPEED_COLUMN}`: 1" in report


def test_report_states_timezone_conclusion():
    report = build_report(_synthetic_result())
    assert "### Timezone of the timestamps" in report
    assert "Conclusion:" in report
