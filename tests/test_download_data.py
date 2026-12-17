"""Offline tests for scripts/download_data.py (no network access)."""

import importlib.util
import zipfile
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
_spec = importlib.util.spec_from_file_location("download_data", _SCRIPT)
download_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(download_data)


def test_extract_csv_from_zip(tmp_path):
    zip_path = tmp_path / "jena.csv.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("jena_climate_2009_2016.csv", "Date Time,T (degC)\n01.01.2009 00:10:00,-8.02\n")

    csv_path = tmp_path / "jena_climate_2009_2016.csv"
    download_data.extract_csv(zip_path, csv_path)

    assert csv_path.read_text().startswith("Date Time,T (degC)")


def test_download_skips_existing_file(tmp_path):
    dest = tmp_path / "already.zip"
    dest.write_bytes(b"x")
    # An invalid URL proves no network call is made when the file exists.
    assert download_data.download("invalid://nowhere", dest) == dest
    assert dest.read_bytes() == b"x"
