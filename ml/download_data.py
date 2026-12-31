"""Download the IBM Telco Customer Churn dataset if not already present."""

import argparse
from pathlib import Path
import urllib.request

from utils.config import DATASET_PATH, DATASET_URL


def download_dataset(output_path: Path = DATASET_PATH, force: bool = False) -> Path:
    """Download the IBM Telco Customer Churn CSV to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        print(f"Dataset already exists at: {output_path}")
        return output_path

    print(f"Downloading IBM Telco Customer Churn dataset from:\n  {DATASET_URL}")
    try:
        urllib.request.urlretrieve(DATASET_URL, output_path)
        print(f"Dataset saved successfully to: {output_path}")
    except Exception as exc:
        print(f"Automatic download failed: {exc}")
        print(
            "\nManual download instructions:\n"
            f"1. Download the CSV from:\n   {DATASET_URL}\n"
            f"2. Save it as:\n   {output_path}"
        )
        raise SystemExit(1) from exc

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download IBM Telco Customer Churn dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download the dataset even if it already exists.",
    )
    args = parser.parse_args()
    download_dataset(force=args.force)
