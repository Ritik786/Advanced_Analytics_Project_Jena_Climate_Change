"""Sanity checks on project settings."""

from jena_forecast import config


def test_paths_live_inside_project():
    for path in (config.RAW_DATA_DIR, config.PROCESSED_DATA_DIR, config.FIGURES_DIR):
        assert config.PROJECT_ROOT in path.parents


def test_splits_are_ordered_and_do_not_overlap():
    assert config.TRAIN_START < config.TRAIN_END < config.VAL_START
    assert config.VAL_START < config.VAL_END < config.TEST_START
    assert config.TEST_START < config.TEST_END


def test_splits_match_agreed_years():
    assert (config.TRAIN_START.year, config.TRAIN_END.year) == (2009, 2014)
    assert config.VAL_START.year == config.VAL_END.year == 2015
    assert config.TEST_START.year == config.TEST_END.year == 2016


def test_forecast_settings():
    assert config.HORIZONS == (1, 24, 168)
    assert config.SEASON_LENGTH == 24
    assert config.SEED == 42
    assert config.TARGET_COLUMN == "T (degC)"


def test_data_url_points_to_jena_zip():
    assert config.DATA_URL.startswith("https://")
    assert config.DATA_URL.endswith("jena_climate_2009_2016.csv.zip")
