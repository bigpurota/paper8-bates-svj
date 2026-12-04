"""Recover historical Wednesday trades from public first-of-month Deribit tape."""
import argparse
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data_deribit import CURRENCIES, INSTRUMENT, KINDS, WINDOWS, archive_write, cache_file, describe_instrument, trade_schema, wednesdays
from .data_tardis import SLICE_MINUTES, messages, native_slice


def collect_day(day, raw, target):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    path, meta = target / f"{day}.parquet", target / f"{day}.json"
    if meta.exists() and path.exists() and json.loads(meta.read_text())["output"] == cache_file(path):
        return
    by_id, instruments, windows, sources = {}, {}, [], []
    for first, last in WINDOWS:
        start = datetime(day.year, day.month, day.day, first, tzinfo=timezone.utc)
        stop = start.replace(hour=last)
        lo, hi = int(start.timestamp()*1000), int(stop.timestamp()*1000)
        label = f"{first:02d}-{last:02d}"
        # Replay partitions use arrival time. Include one subsequent slice for late reports.
        cursor = start
        while cursor <= stop:
            blob, source = native_slice(raw, cursor, "trades")
            sources.append(source)
            for _, batch in messages(blob):
                for trade in batch:
                    symbol, ts = trade["instrument_name"], trade["timestamp"]
                    if not lo <= ts < hi or not INSTRUMENT.fullmatch(symbol):
                        continue
                    if symbol not in instruments:
                        instruments[symbol] = describe_instrument(symbol)
                    info = instruments[symbol]
                    currency = symbol[:3]
                    kind = "option" if info["option_type"] else "future"
                    row = dict(trade, **info, date=day, timestamp_utc=ts, currency=currency,
                               kind=kind, window=label)
                    row["trade_id"] = str(row["trade_id"])
                    for field in ("block_trade_id", "combo_id", "combo_trade_id", "liquidation"):
                        if row.get(field) is not None:
                            row[field] = str(row[field])
                    key = currency, row["trade_id"]
                    previous = by_id.setdefault(key, row)
                    if any(previous.get(k) != row.get(k) for k in ("timestamp", "price", "instrument_name")):
                        raise ValueError(f"Conflicting duplicate {key}")
            cursor += timedelta(minutes=SLICE_MINUTES)
        for currency in CURRENCIES:
            for kind in KINDS:
                rows = [r for r in by_id.values() if (r["window"], r["currency"], r["kind"]) == (label, currency, kind)]
                seqs = {}
                for row in rows:
                    if row.get("trade_seq") is not None:
                        seqs.setdefault(row["instrument_name"], set()).add(row["trade_seq"])
                gaps = sum(max(v) - min(v) + 1 - len(v) for v in seqs.values())
                windows.append(dict(date=str(day), currency=currency, kind=kind, window=label, rows=len(rows),
                                    archived=True, source="tardis_public_replay", missing_seq_in_observed_ranges=gaps))
    with NamedTemporaryFile(dir=target, suffix=".parquet") as temp:
        pq.write_table(pa.Table.from_pylist(list(by_id.values()), schema=trade_schema()), temp.name, compression="zstd")
        archive_write(path, Path(temp.name).read_bytes())
    archive_write(meta, json.dumps(dict(output=cache_file(path), source_slices=sources, windows=windows)).encode())
    print(day, len(by_id), "verified tape trades", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2019, 3, 30))
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    for day in wednesdays(max(args.start, date(2019, 3, 30)), args.end):
        if day.day == 1:
            collect_day(day, args.data_dir / "raw/tardis_history" / str(day), args.data_dir / "cache/replay_history")


if __name__ == "__main__":
    main()
