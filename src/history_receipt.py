"""Export public source requests and original hashes without exporting trade records."""

import argparse
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

from . import data_deribit as deribit
from .data_fred import BASE as FRED
from .data_tardis import BASE as TARDIS
from .history_coverage import CURRENCY_ID, INSTRUMENT_SEQ

UWA_PORTAL = "https://api.research-repository.uwa.edu.au/ws/portalfiles/portal/"
UWA = {"Deribit_w_IV.csv": 78305486, "instrument_name.csv": 78305487,
       "Price_5m.csv": 78305488, "Deribit_BTC_option_all.rds": 78320956}


def deribit_url(path):
    family, *parts = path.parts
    digits = path.name.removesuffix(".json.gz").split("-")
    if family == "dvol":
        start, end = digits
        params = dict(currency=parts[0], start_timestamp=start, end_timestamp=end, resolution="1D")
        return f"{deribit.LIVE}/{deribit.DVOL_METHOD}?{urlencode(params)}"
    currency, kind, day, window, _ = parts
    end = deribit.milliseconds(date.fromisoformat(day), int(window.split("-")[1])) - 1
    if len(digits) == 3:
        end = int(digits[1])
    start, count = digits[0], digits[-1]
    params = dict(currency=currency, kind=kind, start_timestamp=start, end_timestamp=end,
                  count=count, sorting="asc", include_old="true")
    return f"{deribit.HISTORY}/{deribit.TRADE_METHOD}?{urlencode(params)}"


def requests(data):
    raw, cache = data / "raw", data / "cache"
    audit = data.parent / "results/data_audit"
    for report in ("history_probe.json", "early_exact_windows.json"):
        if not (audit / report).exists():
            continue
        meta = json.loads((audit / report).read_bytes())
        for item in [*meta["catalog_checks"], *meta["trade_checks"]]:
            path = Path(item["raw"])
            if not path.resolve().is_relative_to((raw / "deribit_history_probe").resolve()):
                raise ValueError(f"Unexpected probe archive path {path}")
            if not path.is_file():
                continue
            method = item.get("method", "get_instruments")
            params = dict(currency=item["currency"], kind=item["kind"])
            if method == "get_instruments":
                params.update(expired=str(item["expired"]).lower())
            else:
                if item["instrument"]:
                    params = dict(instrument_name=item["instrument"])
                if method == CURRENCY_ID:
                    params.update(start_id="1" if item["currency"] == "BTC" else "ETH-1")
                elif method == INSTRUMENT_SEQ:
                    params.update(start_seq=0)
                else:
                    params.update(start_timestamp=item["start_timestamp"])
                params.update(end_timestamp=item["end_timestamp"], count=1, sorting="asc", include_old="true")
            yield data / path.resolve().relative_to(data.resolve()), f"{deribit.HISTORY}/{method}?{urlencode(params)}", None
    for family in ("trades", "dvol"):
        for path in sorted((raw / "deribit" / family).rglob("*.json.gz")):
            if not path.name.startswith("."):
                yield path, deribit_url(path.relative_to(raw / "deribit")), None
    for file, number in UWA.items():
        path = raw / "uwa" / file
        if path.is_file():
            yield path, f"{UWA_PORTAL}{number}/{file}", None
    for path in sorted((cache / "replay_history").glob("*.json")):
        meta = json.loads(path.read_bytes())
        for entry in meta["source_slices"]:
            yield raw / "tardis_history" / path.stem / entry["raw_file"], TARDIS + "?" + urlencode(entry["params"]), entry
    for path in sorted(cache.glob("deribit_native_ticker_*_coverage.json")):
        meta = json.loads(path.read_bytes())
        for entry in [*meta["requests"], *(meta.get("native_tape") or {}).get("requests", [])]:
            yield raw / "tardis" / meta["date"] / entry["raw_file"], TARDIS + "?" + urlencode(entry["params"]), entry
    fred = cache / "fred_coverage.json"
    if fred.exists():
        for series, info in json.loads(fred.read_bytes())["series"].items():
            yield (raw / "fred" / (series + ".csv"), FRED + "?" + urlencode({"id": series}),
                   {"sha256": info["raw_sha256"]})


def write_receipt(data, output):
    items = {}
    for path, url, archived in requests(data):
        relative = path.relative_to(data).as_posix()
        if path.is_file():
            with path.open("rb") as handle:
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            if archived and archived.get("sha256") and checksum != archived["sha256"]:
                raise ValueError(f"Original and collector hashes differ for {relative}")
        elif archived and archived.get("sha256"):
            checksum = archived["sha256"]
        else:
            raise ValueError(f"No original or collector digest for {relative}")
        row = dict(path=relative, url=url, sha256=checksum)
        if relative in items and items[relative] != row:
            raise ValueError(f"Conflicting source records for {relative}")
        items[relative] = row
    output.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(row, sort_keys=True) + "\n" for _, row in sorted(items.items()))
    deribit.archive_write(output, gzip.compress(blob.encode(), mtime=0))
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/historical_sources/download_requests.jsonl.gz"))
    args = parser.parse_args()
    print(f"{write_receipt(args.data, args.out)} public files indexed in {args.out}")
