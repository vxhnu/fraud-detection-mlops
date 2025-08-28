"""
Downloads Kaggle credit card fraud dataset to data/raw/creditcard.csv
Requires kaggle.json in ~/.kaggle or %USERPROFILE%\.kaggle
"""

import zipfile
from pathlib import Path
import subprocess
import sys

from src.config import RAW_DIR, PROJECT_ROOT

DATASET = "mlg-ulb/creditcardfraud"  # creditcard.csv inside

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "creditcardfraud.zip"
    csv_path = RAW_DIR / "creditcard.csv"

    if csv_path.exists():
        print(f"[download] Found existing {csv_path}, skipping download.")
        return

    # Prefer kaggle CLI for reliability across OS (Python lib wraps it anyway)
    print("[download] Downloading dataset via kaggle CLI...")
    try:
        # 'kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw'
        subprocess.check_call([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", DATASET, "-p", str(RAW_DIR)
        ])
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            "[download] Kaggle CLI failed. Ensure you have kaggle.json "
            "in your user profile .kaggle folder and that 'pip install kaggle' is done."
        ) from e

    # Find the downloaded zip
    zips = list(RAW_DIR.glob("*.zip"))
    if not zips:
        raise SystemExit("[download] No zip found after download.")
    # Use the most recent
    zip_path = max(zips, key=lambda p: p.stat().st_mtime)

    print(f"[download] Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)

    # Validate
    if not csv_path.exists():
        raise SystemExit("[download] creditcard.csv not found after extraction!")

    print(f"[download] Done. CSV at: {csv_path}")

if __name__ == "__main__":
    main()
