"""Download and extract the Jena Climate 2009-2016 dataset into data/raw/.

Usage:
    python scripts/download_data.py [--force]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jena_forecast import config  # noqa: E402


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download `url` to `dest` unless it already exists (or `force` is set)."""
    if dest.exists() and not force:
        print(f"Already downloaded: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"Saved to {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def extract_csv(zip_path: Path, csv_path: Path, force: bool = False) -> Path:
    """Extract the CSV from the zip archive into the same folder."""
    if csv_path.exists() and not force:
        print(f"Already extracted: {csv_path}")
        return csv_path
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(csv_path.name))
        csv_path.write_bytes(zf.read(member))
    print(f"Extracted {csv_path}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = parser.parse_args()

    download(config.DATA_URL, config.RAW_ZIP_PATH, force=args.force)
    extract_csv(config.RAW_ZIP_PATH, config.RAW_CSV_PATH, force=args.force)


if __name__ == "__main__":
    main()
