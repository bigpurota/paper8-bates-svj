"""Archive Deribit trades and daily DVOL. Run with python -I src/data_deribit.py."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import gzip
import json
import re
import sys
import time
import zlib
from datetime import date, datetime, time as utc_time, timedelta, timezone
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HISTORY = "https://history.deribit.com/api/v2/public"
LIVE = "https://www.deribit.com/api/v2/public"
TRADE_METHOD = "get_last_trades_by_currency_and_time"
DVOL_METHOD = "get_volatility_index_data"
PROBE_START = date(2024, 11, 20)
DEFAULT_COUNT = 10000
DVOL_START = date(2021, 3, 24)
CURRENCIES = ("BTC", "ETH")
KINDS = ("option", "future")
WINDOWS = ((14, 17), (8, 11))


def milliseconds(day: date, hour: int = 0) -> int:
    return int(datetime.combine(day, utc_time(hour), tzinfo=timezone.utc).timestamp() * 1000)


def wednesdays(start: date, end: date):
    day = start + timedelta(days=(2 - start.weekday()) % 7)
    while day <= end:
        yield day
        day += timedelta(days=7)


def previous_complete_week(today: date) -> date:
    return today - timedelta(days=today.weekday() + 1)


def archive_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            temporary.write(payload)
            temporary.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


class Deribit:
    def __init__(self, min_interval: float = 0.15, *, max_response_bytes: int = 8 * 1024 * 1024):
        self.min_interval = min_interval
        self.max_response_bytes = max_response_bytes
        self.last_request = 0.0

    def get(self, base: str, method: str, params: dict, archive: Path) -> dict:
        if archive.exists():
            return json.loads(gzip.decompress(archive.read_bytes()))["result"]

        url = f"{base}/{method}?{urlencode(params)}"
        for attempt in range(6):
            wait = self.min_interval - (time.monotonic() - self.last_request)
            if wait > 0:
                time.sleep(wait)
            self.last_request = time.monotonic()
            try:
                request = Request(url, headers={"User-Agent": "Paper8-Research/1.0",
                                                "Accept-Encoding": "gzip"})
                with urlopen(request, timeout=30) as response:
                    if response.headers.get("Content-Encoding") == "gzip":
                        with gzip.GzipFile(fileobj=response) as decoded:
                            payload = decoded.read(self.max_response_bytes + 1)
                    else:
                        payload = response.read(self.max_response_bytes + 1)
                if len(payload) > self.max_response_bytes:
                    raise ValueError(f"Oversized response for {method}")
                document = json.loads(payload)
                if "result" not in document:
                    raise ValueError(f"Deribit JSON-RPC error: {document.get('error')}")
                break
            except (OSError, HTTPException, EOFError, ValueError, zlib.error) as error:
                if isinstance(error, HTTPError) and error.code not in {408, 425, 429, 500, 502, 503, 504}:
                    raise
                if attempt == 5:
                    raise
                delay = 2 ** attempt
                if isinstance(error, HTTPError):
                    retry_after = error.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, int(retry_after))
                print(f"{method} retry in {delay}s: {error}", file=sys.stderr, flush=True)
                time.sleep(delay)
        archive_write(archive, gzip.compress(payload, mtime=0))
        return document["result"]


def trade_batches(client: Deribit, archive: Path, currency: str, kind: str, day: date,
                  window: tuple[int, int], count: int, *, interval: tuple[int, int] | None = None):
    begin, close = window
    lower, upper = interval or (milliseconds(day, begin), milliseconds(day, close) - 1)
    cursor = lower
    folder = archive / "trades" / currency / kind / str(day) / f"{begin:02d}-{close:02d}"
    while True:
        params = dict(currency=currency, kind=kind, start_timestamp=cursor,
                      end_timestamp=upper, count=count, sorting="asc", include_old="true")
        path = folder / (f"{cursor}-{count}.json.gz" if interval is None else
                         f"{cursor}-{upper}-{count}.json.gz")
        result = client.get(HISTORY, TRADE_METHOD, params, path)
        records, has_more = result["trades"], result["has_more"]
        timestamps = [int(record["timestamp"]) for record in records]
        if any(not cursor <= stamp <= upper for stamp in timestamps):
            raise RuntimeError(f"Deribit trades outside closed interval: {path}")
        if not has_more:
            yield records
            return
        if not timestamps:
            raise RuntimeError(f"Deribit returned an empty page with has_more: {path}")
        if timestamps != sorted(timestamps) or timestamps[-1] <= cursor:
            if upper == cursor:
                raise RuntimeError(f"Too many trades at one millisecond for count={count}: {path}")
            # Time partitions also cover delayed blocks if trade-ID ordering is
            # inconsistent with execution timestamps. Neither half shares a cutoff.
            middle = (cursor + upper) // 2
            for subinterval in ((cursor, middle), (middle + 1, upper)):
                yield from trade_batches(client, archive, currency, kind, day, window,
                                         count, interval=subinterval)
            return
        yield records
        # Replay the last timestamp so that a page split within a millisecond
        # cannot drop trades. IDs from adjacent pages are deduplicated.
        cursor = timestamps[-1]


def download_trades(client: Deribit, archive: Path, start: date, end: date, count: int) -> None:
    failures = []
    for day in wednesdays(start, end):
        for begin, close in WINDOWS:
            for currency in CURRENCIES:
                for kind in KINDS:
                    try:
                        pages = trade_batches(client, archive, currency, kind, day,
                                              (begin, close), count)
                        unique_rows = {row["trade_id"] for batch in pages for row in batch}
                        window_result = f"{currency}-{kind}-{begin:02d}={len(unique_rows)}"
                        print(f"{day} {window_result}", flush=True)
                    except (OSError, RuntimeError, ValueError) as error:
                        message = f"{day} {currency} {kind} {begin:02d}–{close:02d}: {error}"
                        failures.append(message)
                        print(message, file=sys.stderr, flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} trade windows failed; rerun to resume.")


def dvol_batches(client: Deribit, archive: Path, currency: str, through: date):
    start = milliseconds(DVOL_START)
    end = milliseconds(through + timedelta(days=1)) - 1
    while True:
        params = dict(currency=currency, start_timestamp=start, end_timestamp=end, resolution="1D")
        path = archive / "dvol" / currency / f"{start}-{end}.json.gz"
        result = client.get(LIVE, DVOL_METHOD, params, path)
        if any(len(row) != 5 or not start <= row[0] <= end for row in result["data"]):
            raise ValueError(f"Malformed DVOL series: {path}")
        yield result["data"]
        continuation = result.get("continuation")
        if continuation is None:
            return
        if not start <= continuation < end:
            raise ValueError(f"DVOL continuation did not advance: {path}")
        end = continuation


def download_dvol(client: Deribit, archive: Path, through: date) -> None:
    for currency in CURRENCIES:
        timestamps = {row[0] for page in dvol_batches(client, archive, currency, through) for row in page}
        print(f"{currency} DVOL: {len(timestamps)} daily observations", flush=True)


class ArchiveReader:
    def get(self, base: str, method: str, params: dict, archive: Path) -> dict:
        return json.loads(gzip.decompress(archive.read_bytes()))["result"]


INSTRUMENT = re.compile(
    r"(?P<base>BTC|ETH)(?:_(?P<quote>[A-Z]+))?-(?P<expiry>\d{1,2}[A-Z]{3}\d{2}|PERPETUAL)"
    r"(?:-(?P<strike>\d+(?:d\d+)?)-(?P<option_type>[CP]))?"
)
MONTHS = {name: index for index, name in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1
)}


def describe_instrument(instrument: str) -> dict:
    match = INSTRUMENT.fullmatch(instrument)
    if not match:
        return dict(expiry=None, strike=None, option_type=None, is_quarterly=False,
                    settlement="unknown")
    expiry_text = match["expiry"]
    expiry = None
    if expiry_text != "PERPETUAL":
        expiry = datetime(2000 + int(expiry_text[-2:]), MONTHS[expiry_text[-5:-2]],
                          int(expiry_text[:-5]), 8, tzinfo=timezone.utc)
    return dict(
        expiry=expiry,
        strike=float(match["strike"].replace("d", ".")) if match["strike"] else None,
        option_type=match["option_type"],
        is_quarterly=bool(expiry and expiry.month in (3, 6, 9, 12) and
                          expiry.weekday() == 4 and (expiry + timedelta(days=7)).month != expiry.month),
        settlement="linear" if match["quote"] else "inverse",
    )


def read_trade_window(archive: Path, currency: str, kind: str, day: date,
                      window: tuple[int, int], count: int) -> tuple[dict, list[dict]]:
    begin, close = window
    label = f"{begin:02d}-{close:02d}"
    instrument_data = {}
    instrument_sequences = {}
    records = {}
    pages, duplicates = 0, 0
    for batch in trade_batches(ArchiveReader(), archive, currency, kind, day, window, count):
        pages += 1
        for record in batch:
            trade_id = str(record["trade_id"])
            if trade_id in records:
                duplicates += 1
                if any(records[trade_id][key] != record[key]
                       for key in ("timestamp", "price", "instrument_name")):
                    raise ValueError(f"Conflicting duplicate {currency} trade ID {trade_id}")
                continue
            instrument_name = record["instrument_name"]
            if instrument_name not in instrument_data:
                instrument_data[instrument_name] = describe_instrument(instrument_name)
            description = instrument_data[instrument_name]
            if record.get("trade_seq") is not None:
                instrument_sequences.setdefault(instrument_name, set()).add(record["trade_seq"])
            records[trade_id] = dict(record, **description, trade_id=trade_id,
                                     currency=currency, kind=kind, date=day, window=label,
                                     timestamp_utc=record["timestamp"])
    rows = list(records.values())
    sequence_gaps = [max(sequence) - min(sequence) + 1 - len(sequence)
                     for sequence in instrument_sequences.values()]
    info = dict(
        date=str(day), currency=currency, kind=kind, window=label, pages=pages, rows=len(rows),
        overlap_duplicates=duplicates, archived=True, instruments=len(instrument_data),
        rows_without_trade_seq=sum(row.get("trade_seq") is None for row in rows),
        missing_seq_in_observed_ranges=sum(sequence_gaps),
        instruments_with_seq_gaps=sum(gap > 0 for gap in sequence_gaps),
        first_timestamp=min((row["timestamp"] for row in rows), default=None),
        last_timestamp=max((row["timestamp"] for row in rows), default=None),
    )
    return info, rows


def trade_schema():
    import pyarrow as pa

    return pa.schema([
        ("trade_id", pa.string()), ("trade_seq", pa.int64()), ("timestamp", pa.int64()),
        ("instrument_name", pa.string()), ("price", pa.float64()), ("mark_price", pa.float64()),
        ("iv", pa.float64()), ("index_price", pa.float64()), ("tick_direction", pa.int8()),
        ("direction", pa.string()), ("contracts", pa.float64()), ("amount", pa.float64()),
        ("block_trade_id", pa.string()), ("combo_id", pa.string()), ("combo_trade_id", pa.string()),
        ("liquidation", pa.string()), ("block_trade_leg_count", pa.int64()),
        ("block_delayed", pa.int64()), ("block_rfq_id", pa.int64()),
        ("starbase_timestamp", pa.int64()), ("starbase_match_id", pa.int64()),
        ("currency", pa.string()), ("kind", pa.string()), ("date", pa.date32()),
        ("window", pa.string()), ("timestamp_utc", pa.timestamp("ms", tz="UTC")),
        ("expiry", pa.timestamp("ms", tz="UTC")), ("strike", pa.float64()),
        ("option_type", pa.string()), ("is_quarterly", pa.bool_()), ("settlement", pa.string()),
    ])


def cache_file(path: Path) -> dict:
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(file=path.name, bytes=path.stat().st_size, sha256=sha256)


def write_trades_cache(archive: Path, target: Path, start: date, end: date,
                       count: int, allow_partial: bool) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = trade_schema()
    path = target / "deribit_trades.parquet"
    with NamedTemporaryFile(dir=target, delete=False) as temporary:
        temp_path = Path(temporary.name)
    windows = []
    optional_strings = ("block_trade_id", "combo_id", "combo_trade_id", "liquidation")
    try:
        with pq.ParquetWriter(temp_path, schema, compression="zstd") as writer:
            for day in wednesdays(start, end):
                for currency in CURRENCIES:
                    for kind in KINDS:
                        for begin, close in WINDOWS:
                            try:
                                info, rows = read_trade_window(
                                    archive, currency, kind, day, (begin, close), count
                                )
                            except FileNotFoundError:
                                if not allow_partial:
                                    raise
                                info = dict(date=str(day), currency=currency, kind=kind,
                                            window=f"{begin:02d}-{close:02d}", rows=0, archived=False)
                                rows = []
                            windows.append(info)
                            if rows:
                                for row in rows:
                                    for name in optional_strings:
                                        if row.get(name) is not None:
                                            row[name] = str(row[name])
                                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return dict(start=str(start), end=str(end), count=count,
                archived_windows=sum(window["archived"] for window in windows),
                expected_windows=len(windows), rows=sum(window["rows"] for window in windows),
                windows=windows, **cache_file(path))


def write_dvol_cache(archive: Path, target: Path, dvol_end: date, allow_partial: bool) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = target / "deribit_dvol.parquet"
    coverage = {}
    rows = []
    for currency in CURRENCIES:
        try:
            records = {
                row[0]: row
                for batch in dvol_batches(ArchiveReader(), archive, currency, dvol_end)
                for row in batch
            }
        except FileNotFoundError:
            if not allow_partial:
                raise
            coverage[currency] = dict(archived=False, rows=0)
            continue
        days = []
        for timestamp, open_, high, low, close in sorted(records.values()):
            day = datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).date()
            days.append(day)
            rows.append(dict(currency=currency, timestamp=timestamp, date=day,
                             open=open_, high=high, low=low, close=close))
        expected_days = (dvol_end - DVOL_START).days + 1
        coverage[currency] = dict(archived=True, rows=len(days), expected_days=expected_days,
                                  missing_days=expected_days - len(days),
                                  first_date=str(days[0]) if days else None,
                                  last_date=str(days[-1]) if days else None)
    schema = pa.schema([
        ("currency", pa.string()), ("timestamp", pa.int64()), ("date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
    ])
    parquet = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet, compression="zstd")
    archive_write(path, parquet.getvalue().to_pybytes())
    return dict(currencies=coverage, **cache_file(path))


def normalize(data_dir: Path, start: date, end: date, dvol_end: date,
              count: int, allow_partial: bool = False) -> dict:
    archive, target = data_dir / "raw" / "deribit", data_dir / "cache"
    target.mkdir(parents=True, exist_ok=True)
    with (archive / ".cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return normalize_locked(archive, target, start, end, dvol_end, count, allow_partial)


def normalize_locked(archive: Path, target: Path, start: date, end: date, dvol_end: date,
                     count: int, allow_partial: bool) -> dict:
    manifest_path = target / "deribit_coverage.json"
    if allow_partial and manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["complete"]:
            print("A complete Deribit cache already exists.", flush=True)
            return previous
    trades = write_trades_cache(archive, target, start, end, count, allow_partial)
    dvol = write_dvol_cache(archive, target, dvol_end, allow_partial)
    complete = trades["archived_windows"] == trades["expected_windows"] and all(
        item["archived"] for item in dvol["currencies"].values()
    )
    coverage = dict(schema_version=1, complete=complete, trades=trades, dvol=dvol)
    archive_write(manifest_path, (json.dumps(coverage, indent=2) + "\n").encode())
    print(f"Deribit: {trades['rows']:,} trade rows, {trades['archived_windows']}/"
          f"{trades['expected_windows']} archived windows, "
          f"{(trades['bytes'] + dvol['bytes']) / 1e6:.2f} MB Parquet", flush=True)
    return coverage


def main() -> None:
    today = datetime.now(timezone.utc).date()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--start", type=date.fromisoformat, default=PROBE_START)
    parser.add_argument("--end", type=date.fromisoformat, default=previous_complete_week(today))
    parser.add_argument("--dvol-end", type=date.fromisoformat, default=today - timedelta(days=1))
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("target", choices=("all", "trades", "dvol", "cache"), default="all", nargs="?")
    parser.add_argument("--allow-partial", action="store_true", help="Cache completed windows during acquisition.")
    args = parser.parse_args()
    if args.start > args.end or not 1 <= args.count <= 10000:
        parser.error("Use start <= end and count in [1, 10000]")
    if args.target == "cache":
        normalize(args.data_dir, args.start, args.end, args.dvol_end, args.count, args.allow_partial)
        return
    archive = args.data_dir / "raw" / "deribit"
    client = Deribit()
    if args.target in ("dvol", "all"):
        download_dvol(client, archive, args.dvol_end)
    if args.target in ("trades", "all"):
        download_trades(client, archive, args.start, args.end, args.count)


if __name__ == "__main__":
    main()
