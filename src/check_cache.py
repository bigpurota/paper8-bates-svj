"""Validate the processed, offline data needed by the replication."""

import argparse
import hashlib
import json
from pathlib import Path

from pyarrow import parquet


ROOT = Path(__file__).resolve().parents[1]
TABLES = ("deribit_trades.parquet", "deribit_dvol.parquet", "fred.parquet", "dm_spot.parquet")
COVERAGE = ("deribit_coverage.json", "fred_coverage.json")


def check_cache(cache):
    row_counts = {}
    reports = {}
    for name in COVERAGE:
        report = json.loads((cache / name).read_text(encoding="utf-8"))
        if report.get("complete") is not True:
            raise ValueError(f"{cache / name} does not record complete collection")
        reports[name] = report
    for name in TABLES:
        rows = parquet.read_metadata(cache / name).num_rows
        if rows == 0:
            raise ValueError(f"{cache / name} contains no rows")
        row_counts[name] = rows
    deribit = reports["deribit_coverage.json"]
    expected_trades = deribit["trades"]["rows"]
    expected_dvol = sum(item["rows"] for item in deribit["dvol"]["currencies"].values())
    if (row_counts["deribit_trades.parquet"], row_counts["deribit_dvol.parquet"]) != (expected_trades, expected_dvol):
        raise ValueError("Deribit cache row counts differ from the coverage report")
    with (cache / "fred.parquet").open("rb") as source:
        fred_digest = hashlib.file_digest(source, "sha256").hexdigest()
    if fred_digest != reports["fred_coverage.json"]["cache_sha256"]:
        raise ValueError("FRED cache differs from the coverage report SHA-256")
    return row_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    args = parser.parse_args()
    try:
        rows = check_cache(args.cache)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Processed cache unavailable or incomplete: {error}\n"
                    "Supply the archived data/cache directory or run make fetch while the historical data remain available.\n")
    for name, count in rows.items():
        print(f"{name}: {count:,} rows")


if __name__ == "__main__":
    main()
