"""Archive delayed Deribit ticker snapshots for a public first-of-month IV audit."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_deribit import WINDOWS, describe_instrument

BASE = "https://api.tardis.dev/v1/data-feeds/deribit"
SLICE_MINUTES = 10
SYMBOLS_PER_REQUEST = 50
MAX_BYTES = 32 * 1024 * 1024


def write_atomic(path: Path, payload: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(payload)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def fetch_tickers(url: str, archive: Path) -> bytes:
    if archive.exists():
        return archive.read_bytes()
    request = Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "Paper8-Research/1.0"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=30) as response:
                payload = response.read(MAX_BYTES + 1)
                encoded = response.headers.get("Content-Encoding") == "gzip"
            if len(payload) > MAX_BYTES:
                raise ValueError(f"Tardis response exceeded {MAX_BYTES} bytes.")
            if not encoded:
                payload = gzip.compress(payload, mtime=0)
            gzip.decompress(payload)
            break
        except (OSError, EOFError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code not in {408, 425, 429, 500, 502, 503, 504}:
                raise
            if attempt == 4:
                raise
            delay = 2 ** attempt
            if isinstance(error, HTTPError) and error.headers.get("Retry-After", "").isdigit():
                delay = max(delay, int(error.headers["Retry-After"]))
            time.sleep(delay)
    write_atomic(archive, payload)
    return payload



def messages(blob: bytes):
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as lines:
        for line in lines:
            if line.strip():
                captured, payload = line.split(b" ", 1)
                yield captured.decode("ascii"), json.loads(payload)["params"]["data"]


def decode_tickers(blob: bytes, instruments: list[str]):
    for captured, ticker in messages(blob):
        instrument = ticker["instrument_name"]
        if instrument not in instruments:
            raise ValueError(f"Unexpected {instrument} in ticker capture")
        if ticker.get("underlying_price") is not None:
            yield dict(
                instrument_name=instrument, timestamp=ticker["timestamp"],
                underlying_price=ticker["underlying_price"], index_price=ticker["index_price"],
                captured_at=captured,
            )


def native_slice(archive: Path, window: datetime, channel: str, symbols: list[str] | None = None):
    begin = window.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    subscription = dict(channel=channel)
    if symbols is not None:
        subscription["symbols"] = symbols
    params = {"from": begin, "sliceSize": SLICE_MINUTES, "filters": json.dumps([subscription])}
    query = urlencode(params)
    checksum = hashlib.sha256(query.encode()).hexdigest()[:12]
    path = archive / f"{window:%H%M}-{checksum}.ndjson.gz"
    blob = fetch_tickers(f"{BASE}?{query}", path)
    provenance = dict(params=params, raw_file=path.name, bytes=len(blob),
                      sha256=hashlib.sha256(blob).hexdigest())
    return blob, provenance


def native_tape(archive: Path, day: date):
    trades, requests = {}, []
    descriptions = {}
    for start_hour, end_hour in WINDOWS:
        start = datetime(day.year, day.month, day.day, start_hour, tzinfo=timezone.utc)
        end = start.replace(hour=end_hour)
        lower, upper = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        for minutes in range(0, int((end - start).total_seconds() // 60), SLICE_MINUTES):
            window = start + timedelta(minutes=minutes)
            blob, provenance = native_slice(archive, window, "trades")
            requests.append(provenance)
            for _, batch in messages(blob):
                for trade in batch:
                    symbol = trade["instrument_name"]
                    if symbol.startswith(("BTC-", "ETH-")) and symbol.endswith(("-C", "-P")):
                        stamp = trade["timestamp"]
                        if not lower <= stamp < upper:
                            continue
                        currency, trade_id = symbol[:3], str(trade["trade_id"])
                        if symbol not in descriptions:
                            descriptions[symbol] = describe_instrument(symbol)
                        trades[currency, trade_id] = dict(
                            **descriptions[symbol], currency=currency, trade_id=trade_id,
                            date=day, timestamp=stamp, instrument_name=symbol, iv=trade.get("iv"),
                            price=trade["price"], index_price=trade["index_price"],
                            window=f"{start_hour:02d}-{end_hour:02d}",
                        )
            print(f"{day} {window:%H:%M}: native trade replay", flush=True)
    return list(trades.values()), requests


def write_parquet(table, path: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pa.BufferOutputStream()
    pq.write_table(table, parquet, compression="zstd")
    payload = parquet.getvalue().to_pybytes()
    write_atomic(path, payload)
    return dict(file=path.name, rows=table.num_rows, bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest())



def download_tickers(data_dir: Path, day: date) -> dict:
    import pandas as pd
    import pyarrow as pa

    cache = data_dir / "cache"
    archive = data_dir / "raw" / "tardis" / str(day)
    archive.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cache / "deribit_coverage.json").read_text())
    windows = [window for window in manifest["trades"]["windows"]
               if window["date"] == str(day) and window["kind"] == "option" and window["archived"]]
    tape_info = None
    if len(windows) == 4:
        tape = pd.read_parquet(cache / "deribit_trades.parquet", columns=["instrument_name", "timestamp"],
                              filters=[("kind", "==", "option"), ("settlement", "==", "inverse"),
                                       ("date", "==", day)])
        tape_source = "official_deribit_archive"
    else:
        replay, tape_requests = native_tape(archive, day)
        if not replay:
            raise ValueError(f"Raw replay contains no Deribit option trades for {day}.")
        tape = pd.DataFrame(replay)
        tape_info = write_parquet(pa.Table.from_pandas(tape, preserve_index=False),
                                  cache / f"deribit_native_tape_{day}.parquet")
        tape_info["requests"] = tape_requests
        tape_source = "exchange_tape_via_tardis"

    tape["slice"] = pd.to_datetime(tape["timestamp"], utc=True, unit="ms").dt.floor(f"{SLICE_MINUTES}min")
    captured, requests = [], []
    for window, trades in tape.groupby("slice"):
        symbols = sorted(trades["instrument_name"].unique())
        for offset in range(0, len(symbols), SYMBOLS_PER_REQUEST):
            selected = symbols[offset:offset + SYMBOLS_PER_REQUEST]
            blob, provenance = native_slice(archive, window, "ticker", selected)
            captured.extend(decode_tickers(blob, selected))
            requests.append(provenance)
            print(f"{day} {window:%H:%M}: {len(selected)} instruments", flush=True)
    schema = pa.schema([
        ("instrument_name", pa.string()), ("timestamp", pa.int64()), ("underlying_price", pa.float64()),
        ("index_price", pa.float64()), ("captured_at", pa.string()),
    ])
    table = pa.Table.from_pylist(captured, schema=schema)
    ticker_info = write_parquet(table, cache / f"deribit_native_ticker_{day}.parquet")
    coverage = dict(schema_version=2, api=BASE, date=str(day), **ticker_info,
                    eligible_trade_rows=len(tape), requests=requests, discovery_source=tape_source,
                    native_tape=tape_info)
    write_atomic(cache / f"deribit_native_ticker_{day}_coverage.json",
                 (json.dumps(coverage, indent=2) + "\n").encode())
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--day", action="append", type=date.fromisoformat)
    args = parser.parse_args()
    days = args.day or [date(2025, 1, 1)]
    if any(day.day != 1 for day in days):
        parser.error("Public Tardis downloads are available for the first day of a month.")
    for day in days:
        result = download_tickers(args.data_dir, day)
        print(f"{day}: {result['rows']:,} native ticker records for "
              f"{result['eligible_trade_rows']:,} trades.", flush=True)


if __name__ == "__main__":
    main()
