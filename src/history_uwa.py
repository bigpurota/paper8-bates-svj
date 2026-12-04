"""Read the archived Hoang–Baur BTC options execution data (CC BY)."""

from __future__ import annotations

import csv
import warnings
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import pyarrow as pa

from .data_deribit import cache_file, describe_instrument, trade_schema
from .history_coverage import market_matches

UWA = "uwa_hoang_baur"
UWA_DOI = "https://doi.org/10.26182/5eabbcb4fbf28"
UWA_DEPOSIT_RANGE = ("2016-11-29", "2020-02-11")
CSV = "Deribit_w_IV.csv"
RDS = "Deribit_BTC_option_all.rds"
CORE_FIELDS = ("timestamp", "price", "instrument_name", "index_price", "direction", "amount")


def row_iterator(path: Path):
    if path.name == RDS:
        import rdata

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message='Missing constructor for R class "tbl(_df)?".*')
            instruments = rdata.read_rds(path)
        if not isinstance(instruments, dict):
            raise ValueError("The UWA RDS should hold one data frame per instrument")
        for symbol, table in instruments.items():
            fields = set(table.columns)
            if not {*CORE_FIELDS, "trade_id", "trade_seq", "iv"} <= fields:
                raise ValueError(f"Unexpected UWA RDS schema for {symbol}: {fields}")
            if not table["instrument_name"].eq(symbol).all():
                raise ValueError(f"The UWA RDS instrument key differs from the rows for {symbol}")
            for row in table.itertuples(index=False, name=None):
                yield fields, dict(zip(table.columns, row))
    elif path.name == CSV:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames)
            for row in reader:
                yield fields, row
    else:
        raise ValueError(f"Expected the original {RDS} or {CSV}, received {path.name}")


def optional_value(row: dict, field: str, cast):
    value = row.get(field)
    if value is None or str(value) in {"", "NA", "nan", "<NA>", "NaT"}:
        return None
    return cast(value)


def int_string(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def read_uwa(path: Path, expected: set[tuple]) -> tuple[dict, dict]:
    """Use native IV/IDs only in the original RDS when those columns exist."""
    hashed = cache_file(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if hashed["sha256"] != sidecar.read_text().split()[0]:
        raise ValueError(f"The UWA file SHA-256 differs from its download digest: {path}")
    groups = defaultdict(list)
    min_stamp, max_stamp = None, None
    descriptions = lru_cache(maxsize=None)(describe_instrument)
    slots = {key[0]: [] for key in expected if key[1:3] == ("BTC", "option")}
    for key in sorted(expected):
        if key[1:3] == ("BTC", "option"):
            slots[key[0]].append((key, *map(int, key[-1].split("-"))))
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    all_fields = set()
    line = 0
    for line, (fields, raw) in enumerate(row_iterator(path), start=1):
        if line == 1 and not set(CORE_FIELDS) <= fields:
            raise ValueError(f"Unexpected UWA execution columns: {fields}")
        all_fields.update(fields)
        stamp = int(raw["timestamp"])
        when = epoch + timedelta(milliseconds=stamp)
        min_stamp = stamp if min_stamp is None else min(min_stamp, stamp)
        max_stamp = stamp if max_stamp is None else max(max_stamp, stamp)
        for window, first, last in slots.get(when.date().isoformat(), ()):
            if not first <= when.hour < last:
                continue
            symbol = raw["instrument_name"]
            if not market_matches(symbol, "BTC", "option"):
                raise ValueError(f"Non-BTC option in UWA input row {line}: {symbol}")
            native = path.name == RDS
            trade_id = optional_value(raw, "trade_id", int_string) if native else None
            if native and not trade_id:
                raise ValueError(f"Missing original trade ID in UWA RDS row {line}")
            rows = dict(
                **descriptions(symbol), currency="BTC", kind="option", date=when.date(), window=window[-1],
                timestamp=stamp, timestamp_utc=stamp, instrument_name=symbol, price=float(raw["price"]),
                index_price=float(raw["index_price"]), direction=raw["direction"], amount=float(raw["amount"]),
                trade_id=trade_id or f"uwa:{line}",
                iv=optional_value(raw, "iv", float) if native else None,
                trade_seq=optional_value(raw, "trade_seq", int) if native else None,
            )
            if native:
                for name in ("block_trade_id", "combo_id", "combo_trade_id", "liquidation"):
                    rows[name] = optional_value(raw, name, str)
                rows["tick_direction"] = optional_value(raw, "tick_direction", int)
            groups[window].append(rows)
    if not line:
        raise ValueError("The UWA execution archive is empty")
    if cache_file(path) != hashed:
        raise ValueError(f"The UWA archive changed while reading it: {path}")
    selected = {window: pa.Table.from_pylist(rows, schema=trade_schema()) for window, rows in groups.items()}
    first_day = (epoch + timedelta(milliseconds=min_stamp)).date().isoformat()
    last_day = (epoch + timedelta(milliseconds=max_stamp)).date().isoformat()
    metadata = dict(input=hashed, license="CC BY", doi=UWA_DOI, rows=line, first_date=first_day, last_date=last_day,
                    min_timestamp=min_stamp, max_timestamp=max_stamp, observed_windows=len(selected),
                    selected_rows=sum(table.num_rows for table in selected.values()),
                    venue_trade_ids=path.name == RDS, venue_iv=path.name == RDS,
                    fields=sorted(all_fields), researcher_iv_used=False,
                    scope="BTC option executions only")
    return selected, metadata
