"""Archive public FRED CSVs and create the long-form research cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SERIES = ("DTB3", "DEXUSEU", "EVZCLS", "IR3TIB01DEM156N")
BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def save_atomic(path: Path, payload: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            temporary.write(payload)
            temporary.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def parse_series(payload: bytes, series: str) -> list[tuple[date, float | None]]:
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
    date_column, value_column = next(reader, ())
    if date_column not in ("observation_date", "DATE") or value_column != series:
        raise ValueError(f"Unexpected CSV columns for {series}: {reader.line_num}")
    records = [(date.fromisoformat(day), None if value in ("", ".") else float(value))
               for day, value in reader if day]
    dates = [day for day, _ in records]
    if not dates or sorted(set(dates)) != dates or not any(value is not None for _, value in records):
        raise ValueError(f"{series} has invalid or empty observations.")
    return records


def fetch_series(series: str, path: Path, refresh: bool):
    if path.exists() and not refresh:
        payload = path.read_bytes()
        return payload, parse_series(payload, series)

    request = Request(f"{BASE}?id={series}", headers={"User-Agent": "Paper8-Research/1.0"})
    for attempt in range(6):
        try:
            with urlopen(request, timeout=30) as response:
                payload = response.read(4 * 1024 * 1024 + 1)
            if len(payload) > 4 * 1024 * 1024:
                raise ValueError(f"{series} exceeded the response-size limit.")
            records = parse_series(payload, series)
            break
        except (OSError, ValueError) as error:
            if isinstance(error, HTTPError) and error.code not in {408, 425, 429, 500, 502, 503, 504}:
                raise
            if attempt == 5:
                raise
            delay = 2 ** attempt
            if isinstance(error, HTTPError):
                retry_after = error.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
            print(f"{series} retry in {delay}s: {error}", file=sys.stderr, flush=True)
            time.sleep(delay)
    save_atomic(path, payload)
    return payload, records


def download_fred(data_dir: Path, refresh: bool = False) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    archive = data_dir / "raw" / "fred"
    cache = data_dir / "cache"
    archive.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    rows, series_coverage = [], {}
    for series in SERIES:
        payload, records = fetch_series(series, archive / f"{series}.csv", refresh)
        observed = [day for day, value in records if value is not None]
        rows.extend({"series": series, "date": day, "value": value} for day, value in records)
        series_coverage[series] = {
            "url": f"{BASE}?id={series}",
            "row_count": len(records),
            "observation_count": len(observed),
            "first_observation": str(observed[0]),
            "last_observation": str(observed[-1]),
            "raw_sha256": hashlib.sha256(payload).hexdigest(),
        }
        print(f"{series}: {len(observed)} observations, {observed[0]} through {observed[-1]}",
              flush=True)
    parquet = pa.BufferOutputStream()
    table = pa.Table.from_pylist(rows, schema=pa.schema([
        ("series", pa.string()), ("date", pa.date32()), ("value", pa.float64()),
    ]))
    pq.write_table(table, parquet, compression="zstd")
    payload = parquet.getvalue().to_pybytes()
    save_atomic(cache / "fred.parquet", payload)
    coverage = {
        "schema_version": 1,
        "complete": True,
        "series": series_coverage,
        "cache_file": "fred.parquet",
        "cache_bytes": len(payload),
        "cache_sha256": hashlib.sha256(payload).hexdigest(),
    }
    save_atomic(cache / "fred_coverage.json", (json.dumps(coverage, indent=2) + "\n").encode())
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--refresh", action="store_true", help="Download a fresh FRED vintage.")
    args = parser.parse_args()
    download_fred(args.data_dir, args.refresh)


if __name__ == "__main__":
    main()
