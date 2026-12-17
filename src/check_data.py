"""Verify raw Kaggle Store Sales data files and auto-extract zip if present."""

import sys
import zipfile
from pathlib import Path

# Support running either `python src/check_data.py` or `python -m src.check_data`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_RAW_DIR, PROJECT_ROOT, REQUIRED_RAW_FILES

ZIP_FILENAME = "store-sales-time-series-forecasting.zip"


def find_zip_archive() -> Path | None:
    """Locate the competition zip file in data/raw or project root."""
    candidates = [
        DATA_RAW_DIR / ZIP_FILENAME,
        PROJECT_ROOT / ZIP_FILENAME,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def extract_if_needed(missing_files: list[str]) -> bool:
    """Extract competition zip into DATA_RAW_DIR when required CSVs are missing."""
    if not missing_files:
        return False

    zip_path = find_zip_archive()
    if zip_path is None:
        return False

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Found archive: {zip_path}")
    print(f"[INFO] Extracting files to: {DATA_RAW_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_RAW_DIR)
    print("[INFO] Extraction completed.\n")
    return True


def check_raw_files() -> int:
    """Check presence and sizes of all required raw CSV files."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in REQUIRED_RAW_FILES if not (DATA_RAW_DIR / f).is_file()]

    extract_if_needed(missing)

    print(f"Checking raw data directory: {DATA_RAW_DIR}")
    print("-" * 60)
    still_missing: list[str] = []

    for filename in REQUIRED_RAW_FILES:
        file_path = DATA_RAW_DIR / filename
        if file_path.is_file():
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"  [OK]      {filename:<24} {size_mb:8.2f} MB")
        else:
            print(f"  [MISSING] {filename:<24}")
            still_missing.append(filename)

    print("-" * 60)
    if still_missing:
        print(
            "\n[ACTION REQUIRED] Missing raw dataset files.\n"
            "Please download 'store-sales-time-series-forecasting.zip' from:\n"
            "  https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data\n"
            f"and place it (or the extracted CSV files) into:\n  {DATA_RAW_DIR}\n"
            "Then re-run: python src/check_data.py"
        )
        return 0

    print("\n[READY] All 7 raw dataset files are present and verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(check_raw_files())
