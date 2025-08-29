#!/usr/bin/env python3
"""
OMIE data downloader script.

Downloads market data files from OMIE (Iberian Peninsula electricity market).
Supports different file types:
- trades/orders: Monthly ZIP files (automatically extracted)
- marginalpdbc: Daily text files

Usage:
    python download_omie.py <prefix> <target_directory> [start_year] [end_year]

Examples:
    python tools/download_omie.py trades data/omie/trades 2023 2024
"""

import argparse
import calendar
import sys
import zipfile
from pathlib import Path

import requests


def get_days_in_month(year: int, month: int) -> int:
    """Get the number of days in a given month and year."""
    return calendar.monthrange(year, month)[1]


def download_file(url: str, filepath: Path) -> bool:
    """
    Download a file from URL to the specified filepath.

    Returns True if successful, False otherwise.
    """
    try:
        print(f"Downloading {filepath.name}...")
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print(f"Successfully downloaded {filepath.name}")
        return True

    except requests.exceptions.RequestException as e:
        print(f"Error downloading {filepath.name}: {e}")
        return False
    except Exception as e:
        print(f"Unexpected error downloading {filepath.name}: {e}")
        return False


def extract_zip(zip_path: Path) -> bool:
    """
    Extract a ZIP file and remove the original ZIP file.

    Returns True if successful, False otherwise.
    """
    try:
        print(f"Extracting {zip_path.name}...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(zip_path.parent)

        print(f"Successfully extracted {zip_path.name}")
        zip_path.unlink()  # Remove the ZIP file
        print(f"Removed ZIP file {zip_path.name}")
        return True

    except zipfile.BadZipFile:
        print(f"Error: {zip_path.name} is not a valid ZIP file")
        return False
    except Exception as e:
        print(f"Error extracting {zip_path.name}: {e}")
        return False


def download_and_process(filename: str, url: str, target_dir: Path) -> bool:
    """
    Download a file and process it (extract if ZIP).

    Returns True if successful, False otherwise.
    """
    filepath = target_dir / filename

    # Skip if file already exists
    if filepath.exists():
        print(f"File {filename} already exists. Skipping download.")
        return True

    # Download the file
    if not download_file(url, filepath):
        return False

    # Extract if it's a ZIP file
    if filename.endswith(".zip"):
        return extract_zip(filepath)

    return True


def download_marginalpdbc(prefix: str, target_dir: Path, start_year: int, end_year: int) -> None:
    """Download daily marginalpdbc files."""
    base_url = "https://www.omie.es/en/file-download"

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            days = get_days_in_month(year, month)

            for day in range(1, days + 1):
                filename = f"{prefix}_{year:04d}{month:02d}{day:02d}.1"
                url = f"{base_url}?parents={prefix}&filename={filename}"
                download_and_process(filename, url, target_dir)


def download_monthly_zips(prefix: str, target_dir: Path, start_year: int, end_year: int) -> None:
    """Download monthly ZIP files for trades/orders."""
    base_url = "https://www.omie.es/en/file-download"

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            filename = f"{prefix}_{year:04d}{month:02d}.zip"
            url = f"{base_url}?parents={prefix}&filename={filename}"
            download_and_process(filename, url, target_dir)


def main() -> None:
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Download OMIE market data files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("prefix", help="File prefix (trades, orders, or marginalpdbc)")
    parser.add_argument("target_directory", help="Target directory for downloads")
    parser.add_argument(
        "start_year", nargs="?", type=int, default=2023, help="Start year (default: 2023)"
    )
    parser.add_argument(
        "end_year", nargs="?", type=int, default=2024, help="End year (default: 2024)"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.start_year > args.end_year:
        print("Error: start_year must be <= end_year", file=sys.stderr)
        sys.exit(1)

    if args.prefix not in ["trades", "orders", "marginalpdbc"]:
        print("Error: prefix must be one of: trades, orders, marginalpdbc", file=sys.stderr)
        sys.exit(1)

    # Create target directory
    target_dir = Path(args.target_directory)
    target_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Downloading {args.prefix} files from {args.start_year} to {args.end_year} to {target_dir}"
    )

    # Download based on prefix type
    if args.prefix == "marginalpdbc":
        download_marginalpdbc(args.prefix, target_dir, args.start_year, args.end_year)
    else:
        download_monthly_zips(args.prefix, target_dir, args.start_year, args.end_year)

    print(f"All downloads completed for {args.prefix}!")


if __name__ == "__main__":
    main()
