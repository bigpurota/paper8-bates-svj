"""Run the separately frozen, supplemental early native exchange-IV diagnostic."""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from http.client import HTTPException
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from . import forward_audit
from .data_deribit import archive_write, cache_file
from .data_tardis import MAX_BYTES, SLICE_MINUTES, SYMBOLS_PER_REQUEST, decode_tickers, native_slice
from .historical_design import COMPARISON_CONFIG, HISTORICAL_CONFIG, scheduled_wednesdays
from .history_cache import checked_file
from .history_coverage import TARDIS_START

PROTOCOL = Path("docs/diagnostics/early_native_iv.md")
TICKER_START = date(2019, 10, 1)
SLICE_MS = SLICE_MINUTES * 60_000
ARRIVAL_MARGIN_MS = 2_000
WINDOWS = ("14-17", "08-11")
KEY = ("instrument_name", "timestamp", "index_price")
FIELDS = (*KEY, "underlying_price")
COUNT_FIELDS = ("design_rows", "eligible", "exact_covered", "ambiguous", "inverted", "matches")


def requests_for(options):
    groups = defaultdict(set)
    selected = options.loc[options["eligible"] & options["index_price"].notna(), list(KEY)]
    for instrument, stamp, _ in selected.itertuples(index=False, name=None):
        boundary, offset = divmod(int(stamp), SLICE_MS)
        groups[boundary].add(instrument)
        if offset < ARRIVAL_MARGIN_MS:
            groups[boundary - 1].add(instrument)
        if offset >= SLICE_MS - ARRIVAL_MARGIN_MS:
            groups[boundary + 1].add(instrument)
    for boundary, symbols in sorted(groups.items()):
        start = datetime.fromtimestamp(boundary * SLICE_MS / 1000, tz=timezone.utc)
        symbols = sorted(symbols)
        for offset in range(0, len(symbols), SYMBOLS_PER_REQUEST):
            yield start, symbols[offset:offset + SYMBOLS_PER_REQUEST]


def read_tape(tape_root: Path, day: date, sample: dict):
    tape = tape_root / f"{day}.parquet"
    meta = tape.with_suffix(".json")
    coverage = json.loads(meta.read_bytes())
    digest = checked_file(tape, coverage["output"])
    expected = {(currency, window) for currency in ("BTC", "ETH") for window in WINDOWS}
    options_meta = [row for row in coverage["windows"] if row["kind"] == "option"]
    if ({(row["currency"], row["window"]) for row in options_meta} != expected or
            any(row["date"] != day.isoformat() or not row["archived"] or
                row.get("source") != "tardis_public_replay" for row in options_meta)):
        raise ValueError(f"Incomplete per-day option replay manifest: {meta}")
    options = pq.read_table(tape, filters=[("currency", "=", "BTC"), ("kind", "=", "option")]).to_pandas()
    if len(options) != sum(row["rows"] for row in options_meta if row["currency"] == "BTC"):
        raise ValueError(f"BTC option tape row count differs from the replay sidecar: {tape}")
    return forward_audit._prepare_options(options, ["BTC"], sample), (
        dict(type="trade_replay", date=str(day), path=str(tape), **digest),
        dict(type="trade_replay_metadata", date=str(day), path=str(meta), **cache_file(meta)),
    )


class Archive:
    def __init__(self, path: Path, budget: int, reserve: int):
        self.path = path
        self.files = {item: item.stat().st_size for item in path.rglob("*.ndjson.gz")}
        self.total = sum(self.files.values())
        self.budget = budget
        self.reserve = reserve
        self.path.mkdir(parents=True, exist_ok=True)

    def get(self, start: datetime, symbols: list[str]):
        folder = self.path / start.date().isoformat()
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < self.reserve + MAX_BYTES or self.total + MAX_BYTES > self.budget:
            raise OSError("Supplemental ticker archive reached its disk budget or reserve")
        blob, source = native_slice(folder, start, "ticker", symbols)
        path = folder / source["raw_file"]
        if path not in self.files:
            self.files[path] = source["bytes"]
            self.total += source["bytes"]
            time.sleep(0.25)
        return blob, dict(type="native_ticker_raw", date=str(start.date()), path=str(path), file=path.name,
                          bytes=source["bytes"], sha256=source["sha256"], slice_utc=start.isoformat(),
                          requested_instruments=len(symbols), symbols="|".join(symbols))


def exact_ticks(options, archive):
    keys = set(options.loc[options["eligible"], list(KEY)].itertuples(index=False, name=None))
    rows = []
    for start, symbols in requests_for(options):
        blob, provenance = archive.get(start, symbols)
        for row in decode_tickers(blob, symbols):
            if tuple(row[key] for key in KEY) in keys:
                rows.append({field: row[field] for field in FIELDS})
        yield provenance
    yield pd.DataFrame.from_records(rows, columns=FIELDS).astype({"index_price": "float64"})


def evaluate(options, tickers, threshold):
    options = options.assign(implied_forward_primary=np.nan)
    match = forward_audit.match_native_tickers(options, tickers)
    stats = forward_audit._reference_check(options, match["native_ticker_exact"], threshold)
    result = []
    for window in WINDOWS:
        subset = options["window"].eq(window)
        rows = stats.loc[subset]
        numbers = dict(design_rows=int(subset.sum()), eligible=int(rows["eligible"].sum()),
                       exact_covered=int(rows["covered"].sum()),
                       ambiguous=int((match.loc[subset, "native_ticker_ambiguous"] & rows["eligible"]).sum()),
                       inverted=int(rows["inverted"].sum()), matches=int(rows["matches"].sum()))
        result.append(dict(window=window, **numbers,
                           p95_abs_error_iv_pp=rows["error"].quantile(.95) if numbers["inverted"] else None,
                           **ratios(numbers)))
    return result


def ratios(counts):
    eligible, covered, matches = (counts[key] for key in ("eligible", "exact_covered", "matches"))
    return dict(coverage=covered / eligible if eligible else None,
                agreement_per_exact=matches / covered if covered else None,
                agreement_per_eligible=matches / eligible if eligible else None)


def csv_write(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    archive_write(path, stream.getvalue().encode())


def publish(output, observations, inputs, resources):
    windows = ("date", "window", "status", *COUNT_FIELDS, "coverage", "agreement_per_exact",
               "agreement_per_eligible", "p95_abs_error_iv_pp", "reason")
    csv_write(output / "by_date.csv", observations, windows)
    csv_write(output / "inputs_sha256.csv", inputs,
              ("type", "date", "path", "file", "bytes", "sha256", "slice_utc", "requested_instruments", "symbols"))
    csv_write(output / "resources.csv", resources, ("date", "ticker_requests", "ticker_bytes", "elapsed_seconds"))
    years = defaultdict(list)
    for row in observations:
        years[row["date"][:4], row["window"]].append(row)
    combined = []
    for (year, window), rows in sorted(years.items()):
        numerical = [row for row in rows if row.get("design_rows") is not None]
        ticker_checked = [row for row in rows if row["status"] == "ticker_checked"]
        counts = {field: sum(row[field] for row in numerical) for field in COUNT_FIELDS}
        comparison = {field: sum(row[field] for row in ticker_checked) for field in COUNT_FIELDS}
        combined.append(dict(year=year, window=window, candidate_dates=len(rows), tape_dates=len(numerical),
                             ticker_checked_dates=len(ticker_checked), ticker_checked_eligible=comparison["eligible"],
                             **counts, **ratios(counts)))
    csv_write(output / "by_year.csv", combined,
              ("year", "window", "candidate_dates", "tape_dates", "ticker_checked_dates", "ticker_checked_eligible",
               *COUNT_FIELDS, "coverage", "agreement_per_exact", "agreement_per_eligible"))


def run(args):
    config = yaml.safe_load(args.config.read_bytes())
    if cache_file(args.config)["sha256"] != args.config.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("The historical design SHA-256 does not match")
    sample = config["sample"]
    comparison = yaml.safe_load(COMPARISON_CONFIG.read_bytes())["sample"]
    frozen = yaml.safe_load(args.native_evidence.read_bytes())
    candidates = [day for day in scheduled_wednesdays(sample)
                  if day.day == 1 and TARDIS_START <= day < date.fromisoformat(comparison["start_date"])]
    if args.day:
        if not set(args.day) <= set(candidates):
            raise ValueError("A requested date lies outside the frozen supplemental calendar")
        candidates = sorted(set(args.day))
    sources = [dict(type=label, path=str(path), **cache_file(path)) for label, path in (
        ("protocol", PROTOCOL), ("historical_config", args.config), ("comparison_config", COMPARISON_CONFIG),
        ("native_evidence", args.native_evidence), ("runner_code", Path(__file__)),
        ("frozen_convention_code", Path(forward_audit.__file__)),
    )]
    archive = Archive(args.raw, args.max_archive_mib * 2**20, args.reserve_gib * 2**30)
    observations, resources = [], []
    for day in candidates:
        start = time.monotonic()
        n_requests, n_bytes = 0, 0
        status, reason = "ticker_checked", ""
        metrics = None
        options = None
        try:
            options, provenance = read_tape(args.tape, day, sample)
            sources.extend(provenance)
            ticks = pd.DataFrame(columns=FIELDS)
            if day < TICKER_START:
                status, reason = "before_ticker_start", "Tardis documents Deribit ticker from 2019-10-01."
            else:
                for item in exact_ticks(options, archive):
                    if isinstance(item, pd.DataFrame):
                        ticks = item
                    else:
                        sources.append(item)
                        n_requests += 1
                        n_bytes += item["bytes"]
            metrics = evaluate(options, ticks, float(frozen["iv_error_pp_exclusive"]))
        except (OSError, EOFError, HTTPException, KeyError, ValueError) as error:
            status, reason = "input_unavailable", str(error)
            if options is not None:
                metrics = evaluate(options, pd.DataFrame(columns=FIELDS), float(frozen["iv_error_pp_exclusive"]))
        if metrics is None:
            metrics = [dict(window=window) for window in WINDOWS]
        observations.extend(dict(date=str(day), status=status, reason=reason, **row) for row in metrics)
        resources.append(dict(date=str(day), ticker_requests=n_requests, ticker_bytes=n_bytes,
                              elapsed_seconds=round(time.monotonic() - start, 3)))
        publish(args.output, observations, sources, resources)
        print(day, status, n_requests, n_bytes, flush=True)
    return any(row["status"] == "input_unavailable" for row in observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HISTORICAL_CONFIG)
    parser.add_argument("--native-evidence", type=Path, default=forward_audit.NATIVE_DESIGN)
    parser.add_argument("--tape", type=Path, default=Path("data/cache/replay_history"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/tardis_early_native"))
    parser.add_argument("--output", type=Path, default=Path("results/historical_sources/early_native"))
    parser.add_argument("--day", type=date.fromisoformat, action="append", help="Run only the given candidate for a pilot")
    parser.add_argument("--max-archive-mib", type=int, default=1024)
    parser.add_argument("--reserve-gib", type=int, default=8)
    args = parser.parse_args()
    if args.max_archive_mib < 1 or args.reserve_gib < 0:
        parser.error("Require a positive archive allocation and a nonnegative disk reserve")
    if run(args):
        parser.exit(1, "At least one early date could not be verified; see by_date.csv.\n")


if __name__ == "__main__":
    main()
