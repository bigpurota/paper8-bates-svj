"""Probe Deribit archive coverage. Run online commands only on the data server."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPException
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_deribit import (CURRENCIES, HISTORY, INSTRUMENT, KINDS, TRADE_METHOD, WINDOWS,
                              Deribit, archive_write, describe_instrument, milliseconds, wednesdays)

SEARCH_START = date(2016, 1, 1)
TARDIS_START = date(2019, 3, 30)
COMPARISON = (date(2024, 12, 4), date(2026, 11, 25))
CURRENCY_ID = "get_last_trades_by_currency"
INSTRUMENT_TIME = "get_last_trades_by_instrument_and_time"
INSTRUMENT_SEQ = "get_last_trades_by_instrument"
SOURCES = {
    "deribit_history": "https://statics.deribit.com/files/DeribitInstitutionalSetupGuide.pdf#page=32",
    "deribit_archived_instruments": "https://statics.deribit.com/files/DeribitInstitutionalSetupGuide.pdf#page=12",
    "deribit_currency_id": "https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency",
    "deribit_instrument_time": "https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument_and_time",
    "deribit_instrument_sequence": "https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument",
    "tardis_coverage": "https://docs.tardis.dev/historical-data-details/deribit",
    "tardis_entitlement": "https://docs.tardis.dev/api/http-api-reference",
    "tardis_historical_promotion": "https://insights.deribit.com/exchange-updates/celebrating-our-tardis-dev-partnership-get-free-historical-data/",
    "volar_trade_tape_and_research_grant": "https://www.volardata.com/#pricing",
}


def as_utc(stamp: int) -> str:
    return datetime.fromtimestamp(stamp / 1000, tz=timezone.utc).isoformat()


def write_json(path: Path, document: dict) -> None:
    archive_write(path, (json.dumps(document, indent=2) + "\n").encode())


def yearly_periods(start: date, end: date):
    for year in range(start.year, end.year + 1):
        yield max(start, date(year, 1, 1)), min(end, date(year, 12, 31))


def study_windows(start: date, end: date):
    for day in wednesdays(start, end):
        for currency in CURRENCIES:
            for kind in KINDS:
                for begin, close in WINDOWS:
                    yield day, currency, kind, begin, close


def window_key(day: date, currency: str, kind: str, begin: int, close: int) -> str:
    return f"{day}/{currency}/{kind}/{begin:02d}-{close:02d}"


def plan(start: date, end: date, report: dict) -> tuple[list[dict], dict]:
    observations = {item["window"]: item["status"] for item in report.get("trade_checks", [])
                    if item.get("window")}
    rows = []
    for day, currency, kind, begin, close in study_windows(start, end):
        key = window_key(day, currency, kind, begin, close)
        if day < TARDIS_START:
            tardis = "before_documented_coverage"
        else:
            tardis = "first_day_public_sample" if day.day == 1 else "requires_entitlement"
        rows.append(dict(date=str(day), currency=currency, kind=kind,
                         window=f"{begin:02d}-{close:02d}",
                         start_timestamp=milliseconds(day, begin),
                         end_timestamp=milliseconds(day, close) - 1,
                         comparison=COMPARISON[0] <= day <= COMPARISON[1],
                         deribit_probe=observations.get(key, "unprobed"), tardis_access=tardis))
    return rows, dict(
        start=str(start), end=str(end), wednesdays=len({row["date"] for row in rows}),
        windows=len(rows), source_docs=SOURCES,
        comparison_windows=sum(row["comparison"] for row in rows),
        deribit_probe=dict(Counter(row["deribit_probe"] for row in rows)),
        tardis_access=dict(Counter(row["tardis_access"] for row in rows)),
    )


def market_matches(name: str, currency: str, kind: str) -> bool:
    match = INSTRUMENT.fullmatch(name)
    return bool(match and match["base"] == currency and not match["quote"]
                and (match["option_type"] is not None) == (kind == "option"))


def checked_trades(result: dict, lower: int, upper: int, *, instrument: str | None = None):
    rows, has_more = result["trades"], result["has_more"]
    if not isinstance(rows, list) or type(has_more) is not bool or (has_more and not rows):
        raise ValueError("Invalid Deribit trades/has_more response")
    for row in rows:
        if (not row["trade_id"] or not row["instrument_name"]
                or not lower <= row["timestamp"] <= upper
                or (instrument is not None and row["instrument_name"] != instrument)):
            raise ValueError("Trade identity or timestamp is outside the request")
    return rows, has_more


class Probe:
    def __init__(self, client: Deribit, archive: Path):
        self.client = client
        self.archive = archive
        self.trade_checks = []
        self.catalog_checks = []

    def trade(self, currency: str, kind: str, method: str, lower: int, upper: int,
              *, instrument: str | None = None, window: str | None = None):
        scope = dict(instrument_name=instrument) if instrument else dict(currency=currency, kind=kind)
        cursor = dict(start_timestamp=lower)
        if method == INSTRUMENT_SEQ:
            cursor = dict(start_seq=0)
        elif method == CURRENCY_ID:
            cursor = dict(start_id="1" if currency == "BTC" else "ETH-1")
        params = dict(**scope, **cursor, end_timestamp=upper, count=1, sorting="asc", include_old="true")
        path = self.archive / method / currency / kind / f"{instrument or 'market'}-{lower}-{upper}.json.gz"
        item = dict(currency=currency, kind=kind, method=method, window=window,
                    instrument=instrument, start_timestamp=lower, end_timestamp=upper,
                    status="empty_unverified", raw=str(path), earliest_trade=None)
        try:
            result = self.client.get(HISTORY, method, params, path)
            rows, has_more = checked_trades(result, lower, upper, instrument=instrument)
            if len(rows) > 1 or any(not market_matches(row["instrument_name"], currency, kind)
                                    for row in rows):
                raise ValueError("Unexpected market or count in Deribit response")
            item["has_more"] = has_more
            if rows:
                row = rows[0]
                item["status"] = "observed_trade"
                item["earliest_trade"] = dict(timestamp=row["timestamp"], utc=as_utc(row["timestamp"]),
                                              instrument=row["instrument_name"], trade_id=str(row["trade_id"]),
                                              trade_seq=row.get("trade_seq"))
        except (OSError, EOFError, HTTPException, KeyError, TypeError, ValueError) as error:
            item.update(status="request_error", error=str(error))
        self.trade_checks.append(item)
        return item

    def catalog(self, currency: str, kind: str, supplied: list[dict]):
        instruments = {row["instrument_name"]: row for row in supplied
                       if market_matches(row.get("instrument_name", ""), currency, kind)}
        for expired in (False, True):
            path = self.archive / "get_instruments" / f"{currency}-{kind}-{expired}.json.gz"
            check = dict(currency=currency, kind=kind, expired=expired, raw=str(path))
            try:
                rows = self.client.get(HISTORY, "get_instruments", dict(currency=currency, kind=kind,
                                       expired=str(expired).lower()), path)
                if not isinstance(rows, list):
                    raise ValueError("Unexpected historical catalog response")
                rows = [row for row in rows if market_matches(row.get("instrument_name", ""), currency, kind)]
                instruments.update((row["instrument_name"], row) for row in rows)
                dates = [catalog_bounds(row)[0] for row in rows if catalog_bounds(row)[0] is not None]
                check.update(instruments=len(rows), oldest_listing_utc=as_utc(min(dates)) if dates else None)
            except (OSError, EOFError, HTTPException, KeyError, TypeError, ValueError) as error:
                check["error"] = str(error)
            self.catalog_checks.append(check)
        return instruments.values()

    def summary(self) -> dict:
        series = {}
        for currency in CURRENCIES:
            for kind in KINDS:
                market = [r for r in self.trade_checks if (r["currency"], r["kind"]) == (currency, kind)]
                series[f"{currency}/{kind}"] = {}
                for method in (TRADE_METHOD, CURRENCY_ID, INSTRUMENT_TIME, INSTRUMENT_SEQ):
                    rows = [item for item in market if item["method"] == method]
                    series[f"{currency}/{kind}"][method] = dict(
                        statuses=dict(Counter(item["status"] for item in rows)),
                        oldest_witness=min((r["earliest_trade"] for r in rows if r["earliest_trade"]),
                                           key=lambda row: row["timestamp"], default=None))
        return dict(source_docs=SOURCES, series=series, catalog_checks=self.catalog_checks,
                    trade_checks=self.trade_checks)


def catalog_bounds(row: dict) -> tuple[int | None, int | None]:
    expiry = describe_instrument(row["instrument_name"])["expiry"]
    listed = row.get("creation_timestamp")
    closed = row.get("expiration_timestamp")
    return (int(listed) if listed is not None else None,
            (int(closed) if closed else int(expiry.timestamp() * 1000)) if expiry else None)


def select_instruments(catalog, lower: int, upper: int, count: int) -> list[dict]:
    """Select older distinct listings; their existence does not imply execution."""
    dated = []
    perpetuals = []
    for row in catalog:
        listed, expiry = catalog_bounds(row)
        if listed is not None and listed > upper:
            continue
        if row["instrument_name"].endswith("-PERPETUAL"):
            perpetuals.append(row)
        elif expiry is not None and expiry >= lower:
            dated.append((expiry, listed or expiry, row["instrument_name"], row))
    # Span old expiries instead of using every strike on the first expiry.
    candidates = {}
    for expiry, _, _, row in sorted(dated):
        candidates.setdefault(expiry, row)
    return perpetuals + list(candidates.values())[:count]


def load_supplied_catalog(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        document = json.loads(path.read_bytes())
        items = document.get("result") if isinstance(document, dict) else document
        if not isinstance(items, list):
            raise ValueError(f"Expected a list of instrument objects in {path}")
        rows.extend(dict(instrument_name=item) if isinstance(item, str) else item for item in items)
    return rows


def run_probe(args) -> dict:
    checker = Probe(Deribit(min_interval=0.25, max_response_bytes=64 * 1024 * 1024), args.raw_dir)
    supplied = load_supplied_catalog(args.catalog_json)
    lower, upper = milliseconds(args.start), milliseconds(args.end + timedelta(days=1)) - 1
    control_dates = {date(2024, 11, 20), date(2024, 11, 27), date(2025, 1, 1)} | set(args.on_date)
    if args.all_wednesdays:
        control_dates.update(wednesdays(args.start, args.end))
    for currency in CURRENCIES:
        for kind in KINDS:
            if args.start == SEARCH_START:
                checker.trade(currency, kind, CURRENCY_ID, lower, upper)
            for start, end in yearly_periods(args.start, args.end):
                checker.trade(currency, kind, TRADE_METHOD, milliseconds(start),
                              milliseconds(end + timedelta(days=1)) - 1)
            if args.catalog_choices:
                catalog = checker.catalog(currency, kind, supplied)
                for row in select_instruments(catalog, lower, upper, args.catalog_choices):
                    name = row["instrument_name"]
                    _, expires = catalog_bounds(row)
                    close = min(upper, expires) if expires is not None else upper
                    checker.trade(currency, kind, INSTRUMENT_TIME, lower, close, instrument=name)
                    if args.start == SEARCH_START:
                        checker.trade(currency, kind, INSTRUMENT_SEQ, lower, close, instrument=name)
            for day in sorted(day for day in control_dates if args.start <= day <= args.end):
                for begin, close in WINDOWS:
                    checker.trade(currency, kind, TRADE_METHOD, milliseconds(day, begin),
                                  milliseconds(day, close) - 1, window=window_key(day, currency, kind, begin, close))
            write_json(args.output, checker.summary())
            print(f"Checked {currency} {kind}; report in {args.output}", flush=True)
    return checker.summary()


def instrument_trade_pages(client: Deribit, archive: Path, instrument: str, lower: int, upper: int,
                           count: int):
    """Page one instrument in a fixed, inclusive timestamp interval by trade sequence."""
    next_seq = None
    while True:
        cursor = dict(start_timestamp=lower) if next_seq is None else dict(start_seq=next_seq)
        method = INSTRUMENT_TIME if next_seq is None else INSTRUMENT_SEQ
        params = dict(instrument_name=instrument, **cursor, end_timestamp=upper,
                      count=count, sorting="asc", include_old="true")
        path = archive / instrument / f"{lower}-{upper}-{count}" / f"{method}-{next_seq}.json.gz"
        records, has_more = checked_trades(client.get(HISTORY, method, params, path), lower, upper,
                                          instrument=instrument)
        sequences = [row["trade_seq"] for row in records]
        if (sequences != sorted(set(sequences)) or
                (sequences and next_seq is not None and sequences[0] < next_seq)):
            raise ValueError(f"Trade sequence repeated or out of order: {path}")
        yield records
        if not has_more:
            return
        next_seq = sequences[-1] + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=SEARCH_START)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Inclusive study cutoff, UTC")
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("plan", help="Write the Wednesday calendar offline")
    offline.add_argument("--probe-report", type=Path)
    offline.add_argument("--output", type=Path, default=Path("results/data_audit/history_windows.csv"))
    online = commands.add_parser("probe", help="Collect minimal positive trade evidence on the data server")
    online.add_argument("--raw-dir", type=Path, default=Path("data/raw/deribit_history_probe"))
    online.add_argument("--output", type=Path, default=Path("results/data_audit/history_probe.json"))
    online.add_argument("--all-wednesdays", action="store_true", help="Also request one trade for each window")
    online.add_argument("--on-date", type=date.fromisoformat, action="append", default=[])
    online.add_argument("--catalog-choices", type=int, default=8, help="Old expiries per market (0 skips catalogs)")
    online.add_argument("--catalog-json", type=Path, action="append", default=[],
                        help="Additional local archival instrument catalog, JSON list or result envelope")
    fallback = commands.add_parser("instrument", help="Archive one instrument in a Wednesday window by trade sequence")
    fallback.add_argument("instrument")
    fallback.add_argument("--date", type=date.fromisoformat, required=True)
    fallback.add_argument("--window", choices=("14-17", "08-11"), required=True)
    fallback.add_argument("--count", type=int, default=1_000)
    fallback.add_argument("--raw-dir", type=Path, default=Path("data/raw/deribit_history_instruments"))
    args = parser.parse_args()
    if args.end < args.start or args.end >= date.today():
        parser.error("Require start <= end and a completed end date")
    if args.command == "probe":
        if args.catalog_choices < 0:
            parser.error("--catalog-choices must be nonnegative")
        print(json.dumps(run_probe(args)["series"], indent=2))
        return
    if args.command == "instrument":
        if (not args.start <= args.date <= args.end or args.date.weekday() != 2 or
                not INSTRUMENT.fullmatch(args.instrument) or not 1 <= args.count <= 10_000):
            parser.error("Require a Wednesday in range, a BTC/ETH instrument, and 1 <= count <= 10000")
        begin, close = map(int, args.window.split("-"))
        pages = list(instrument_trade_pages(Deribit(min_interval=0.25), args.raw_dir, args.instrument,
                                           milliseconds(args.date, begin), milliseconds(args.date, close) - 1,
                                           args.count))
        rows = [row for page in pages for row in page]
        if len({row["trade_id"] for row in rows}) != len(rows):
            raise ValueError("Duplicated trade IDs across instrument pages")
        print(json.dumps(dict(instrument=args.instrument, date=str(args.date), window=args.window,
                              pages=len(pages), rows=len(rows), status="observed_trade" if rows else "empty_unverified")))
        return
    report = json.loads(args.probe_report.read_bytes()) if args.probe_report else {}
    rows, summary = plan(args.start, args.end, report)
    if not rows:
        parser.error("The date range contains no Wednesdays")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    archive_write(args.output, output.getvalue().encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
