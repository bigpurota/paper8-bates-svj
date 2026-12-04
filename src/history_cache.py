"""Assemble a checked historical research cache from existing server archives."""

from __future__ import annotations

import argparse
import bisect
import csv
import fcntl
import gzip
import json
import shutil
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml

from .data_deribit import TRADE_METHOD, cache_file, milliseconds, trade_schema
from .data_tardis import SLICE_MINUTES
from .history_coverage import SOURCES, TARDIS_START
from .history_uwa import CORE_FIELDS, UWA, UWA_DEPOSIT_RANGE, UWA_DOI, read_uwa
from .historical_design import (AVAILABILITY_FILE, COVERAGE_FILE, HISTORICAL_CONFIG, WINDOW_FIELDS,
                                archive_coverage, expected_windows, historical)

OFFICIAL = "deribit_history_api"
REPLAY = "tardis_public_replay"
SOURCE_FIELDS = ("source", "source_state", "probe_status", "official_rows", "replay_rows",
                 "replay_noninverse_rows", "shared_trade_ids", "official_only_trade_ids", "replay_only_trade_ids",
                 "uwa_rows", "uwa_match_basis", "uwa_matching_rows", "uwa_only_rows")
TRADE_IDENTITY = ("timestamp", "instrument_name", "price", "iv", "index_price", "direction", "amount", "trade_seq")


def load_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def dump_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def checked_file(path: Path, metadata: dict) -> dict:
    actual = cache_file(path)
    if any(actual[field] != metadata[field] for field in ("file", "bytes", "sha256")):
        raise ValueError(f"File does not match archived metadata: {path}")
    count = metadata.get("rows")
    if count is not None and pq.ParquetFile(path).metadata.num_rows != count:
        raise ValueError(f"Parquet row count does not match archived metadata: {path}")
    return actual


def key(row: dict) -> tuple:
    return tuple(str(row[name]) for name in WINDOW_FIELDS)


def window_metadata(rows: list[dict], path: Path) -> dict:
    window_map = {}
    for row in rows:
        window = key(row)
        n = row["rows"]
        if window in window_map or type(n) is not int or n < 0 or type(row["archived"]) is not bool:
            raise ValueError(f"Invalid or duplicate window {window} in {path}")
        if not row["archived"] and n:
            raise ValueError(f"Unarchived input has rows for {window} in {path}")
        window_map[window] = row
    return window_map


def split_trades(table: pa.Table, metadata: dict, day: str, origin: Path) -> dict:
    if not table.schema.equals(trade_schema()):
        raise ValueError(f"Unexpected trade schema: {origin}")
    timestamp = table["timestamp"].to_numpy()
    stamp = pc.cast(table["timestamp_utc"], pa.int64()).to_numpy()
    if table.num_rows and not (timestamp == stamp).all():
        raise ValueError(f"UTC timestamps differ from execution times in {origin}")
    parts = defaultdict(list)
    identities = set()
    dates = table["date"].to_pylist()
    if any(str(value) != day for value in dates):
        raise ValueError(f"Bad trade date in {origin}")
    day = str(day)
    columns = (table[name].to_pylist() for name in ("currency", "kind", "window", "trade_id"))
    for i, (currency, kind, window, trade_id) in enumerate(zip(*columns)):
        window_key = (day, currency, kind, window)
        identity = currency, trade_id
        if not trade_id or identity in identities or window_key not in metadata:
            raise ValueError(f"Invalid or duplicate trade {identity} in {origin}")
        identities.add(identity)
        parts[window_key].append(i)
    result = {}
    for window, record in metadata.items():
        indices = parts.get(window, [])
        if len(indices) != record["rows"]:
            raise ValueError(f"Window counter differs for {window} in {origin}")
        if indices:
            first, last = map(int, window[-1].split("-"))
            begin, end = (milliseconds(date.fromisoformat(day), hour) for hour in (first, last))
            selected = timestamp[indices]
            if not ((begin <= selected) & (selected < end)).all():
                raise ValueError(f"Trade time lies outside {window} in {origin}")
            result[window] = table.take(indices)
    return result


def replay_slices(plan: set[tuple], day: str, source: dict, raw: Path, *, history_start=TARDIS_START) -> dict:
    parsed = date.fromisoformat(day)
    if parsed < history_start or parsed.day != 1:
        raise ValueError(f"Public replay date outside first-day entitlement: {day}")
    expected = set()
    for window in {entry[-1] for entry in plan}:
        first, last = map(int, window.split("-"))
        midnight = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        expected.update(midnight + timedelta(minutes=m) for m in range(first * 60, last * 60 + 1, SLICE_MINUTES))
    seen = {}
    for slice_info in source["source_slices"]:
        params = slice_info["params"]
        begin = datetime.fromisoformat(params["from"].replace("Z", "+00:00"))
        if (begin not in expected or begin in seen or params["sliceSize"] != SLICE_MINUTES
                or json.loads(params["filters"]) != [{"channel": "trades"}]):
            raise ValueError(f"Unexpected trade replay slice {params} for {day}")
        name = slice_info["raw_file"]
        if Path(name).name != name:
            raise ValueError(f"Invalid raw replay filename: {name}")
        path = raw / day / name
        seen[begin] = checked_file(path, dict(file=name, **slice_info))
    if expected != set(seen):
        raise ValueError(f"Replay {day} is missing {len(expected - set(seen))} required slices")
    return dict(raw_slices=len(seen), source_slices=list(seen.values()))


def id_comparison(official: pa.Table, replay: pa.Table, window: tuple) -> dict:
    ingested = []
    for table in (official, replay):
        columns = table.select(("trade_id", *TRADE_IDENTITY)).to_pydict()
        ingested.append(dict(zip(columns["trade_id"], zip(*(columns[name] for name in TRADE_IDENTITY)))))
    left, right = ingested
    shared = left.keys() & right.keys()
    for trade_id in shared:
        for name, a, b in zip(TRADE_IDENTITY, left[trade_id], right[trade_id]):
            if a is not None and b is not None and a != b:
                raise ValueError(f"Conflicting overlapping trade {trade_id}, field {name}, window {window}")
    return dict(shared_trade_ids=len(shared), official_only_trade_ids=len(left) - len(shared),
                replay_only_trade_ids=len(right) - len(shared))


def replay_sequence_stats(table: pa.Table) -> tuple[int, int]:
    sequences = defaultdict(set)
    missing = 0
    for symbol, sequence in zip(table["instrument_name"].to_pylist(), table["trade_seq"].to_pylist()):
        if sequence is None:
            missing += 1
        else:
            sequences[symbol].add(sequence)
    return (missing, sum(max(values) - min(values) + 1 - len(values) for values in sequences.values()))


def combine_window(window, official, replay, official_meta, replay_meta, probe_status):
    counts = dict(official_rows=official.num_rows, replay_rows=replay.num_rows)
    inverse = replay.filter(pc.equal(replay["settlement"], "inverse"))
    counts["replay_noninverse_rows"] = replay.num_rows - inverse.num_rows
    overlap = id_comparison(official, inverse, window) if official_meta.get("archived") and replay_meta else {}
    missing_seq, sequence_gaps = replay_sequence_stats(inverse) if replay.num_rows else (0, 0)
    _, total_replay_gaps = replay_sequence_stats(replay) if replay.num_rows else (0, 0)
    if replay_meta and replay_meta["missing_seq_in_observed_ranges"] != total_replay_gaps:
        raise ValueError(f"Replayed sequence gaps differ from the manifest for {window}")
    if official.num_rows:
        selected, source = official, OFFICIAL
        missing_seq = official_meta.get("rows_without_trade_seq", 0)
        sequence_gaps = official_meta.get("missing_seq_in_observed_ranges", 0)
        archived = not (sequence_gaps or missing_seq or overlap.get("replay_only_trade_ids"))
        state = "official_observed" if archived else "official_coverage_discrepancy"
    elif inverse.num_rows:
        selected, source = inverse, REPLAY
        archived = not (missing_seq or sequence_gaps)
        state = "replay_observed" if archived else "replay_sequence_incomplete"
    else:
        selected, archived = official, False
        source = REPLAY if replay_meta else OFFICIAL if (official_meta.get("archived") or probe_status) else None
        state = "empty_unverified" if source else "unobserved"
    return selected, dict(zip(WINDOW_FIELDS, window)) | dict(
        rows=selected.num_rows, archived=archived, source=source, source_state=state,
        probe_status=probe_status, missing_seq_in_observed_ranges=sequence_gaps,
        rows_without_trade_seq=missing_seq, **counts, **overlap)


def add_uwa(selected: pa.Table, info: dict, uwa: pa.Table, *, native_ids: bool):
    info["uwa_rows"] = uwa.num_rows
    if not uwa.num_rows:
        return selected
    if len(uwa["trade_id"].unique()) != uwa.num_rows:
        raise ValueError(f"Duplicated UWA identifiers in {key(info)}")
    if selected.num_rows:
        if native_ids:
            compared = id_comparison(selected, uwa, key(info))
            basis, overlap = "native_id", compared["shared_trade_ids"]
        else:
            def execution_counts(table):
                columns = table.select(CORE_FIELDS).to_pydict()
                return Counter(zip(*(columns[name] for name in CORE_FIELDS)))

            basis = "execution_fields_and_multiplicity"
            overlap = sum((execution_counts(selected) & execution_counts(uwa)).values())
        info.update(uwa_match_basis=basis, uwa_matching_rows=overlap, uwa_only_rows=uwa.num_rows - overlap)
        return selected
    missing, gaps = replay_sequence_stats(uwa)
    verified = native_ids and not (missing or gaps)
    state = "uwa_original_observed" if verified else "uwa_observed_completeness_unverified"
    info.update(source=UWA, source_state=state, archived=verified, rows=uwa.num_rows,
                rows_without_trade_seq=missing, missing_seq_in_observed_ranges=gaps)
    return uwa


def read_replay(path, raw, day, plan):
    meta_path = path.with_suffix(".json")
    if not meta_path.is_file():
        return {}, {}, {}
    meta = load_json(meta_path)
    checked_file(path, meta["output"])
    windows = window_metadata(meta["windows"], meta_path)
    if set(windows) != plan or any(record.get("source") != REPLAY for record in windows.values()):
        raise ValueError(f"Replay window manifest differs from the eligible calendar for {day}")
    slices = replay_slices(plan, day, meta, raw)
    groups = split_trades(pq.read_table(path), windows, day, path)
    return groups, windows, dict(parquet=meta["output"], manifest=cache_file(meta_path), **slices)


def copy_auxiliary(cache: Path, staged: Path, archive: dict, sample: dict, calendar: set[str]) -> dict:
    report = {}
    fred_path = cache / "fred_coverage.json"
    fred = load_json(fred_path)
    if fred.get("complete") is not True:
        raise ValueError("The archived FRED snapshot is incomplete")
    fred_meta = dict(file=fred["cache_file"], bytes=fred["cache_bytes"], sha256=fred["cache_sha256"])
    parquet = cache / "fred.parquet"
    report["fred"] = checked_file(parquet, fred_meta)
    fred_rows = pq.read_table(parquet).to_pylist()
    fred_groups = defaultdict(list)
    for row in fred_rows:
        fred_groups[row["series"]].append((row["date"], row["value"]))
    for name, meta in fred["series"].items():
        series = fred_groups[name]
        observed = [day for day, value in series if value is not None]
        if (len(series) != meta["row_count"] or len(observed) != meta["observation_count"] or
                observed != sorted(set(observed)) or
                [str(observed[0]), str(observed[-1])] != [meta["first_observation"], meta["last_observation"]]):
            raise ValueError(f"Observed FRED range/count differs for {name}")
    rates = [day for day, value in fred_groups[sample["rate_series"]] if value is not None]
    if not rates:
        raise ValueError("No observed rates for the frozen sample's FRED series")
    first_day = date.fromisoformat(min(calendar))
    last_day = date.fromisoformat(max(calendar))
    prior = bisect.bisect_left(rates, first_day)
    if not prior:
        raise ValueError("No rate observation strictly before the first scheduled trade day")
    last_prior = bisect.bisect_left(rates, last_day)
    report["fred"].update(series=sample["rate_series"], preceding_first_wednesday=str(rates[prior - 1]),
                          preceding_last_wednesday=str(rates[last_prior - 1]), coverage=cache_file(fred_path))
    dvol_path = cache / "deribit_dvol.parquet"
    report["dvol"] = checked_file(dvol_path, archive["dvol"])
    dvol_rows = defaultdict(list)
    for row in pq.read_table(dvol_path, columns=["currency", "date"]).to_pylist():
        dvol_rows[row["currency"]].append(row["date"])
    for name, meta in archive["dvol"]["currencies"].items():
        dates = dvol_rows[name]
        if (len(dates) != meta["rows"] or len(set(dates)) != len(dates) or
                (dates and (str(min(dates)), str(max(dates))) != (meta["first_date"], meta["last_date"]))):
            raise ValueError(f"DVOL observed range/count differs for {name}")
    fred_coverage = cache_file(fred_path)
    for path, digest in ((fred_path, fred_coverage), (parquet, report["fred"]), (dvol_path, report["dvol"])):
        destination = staged / path.name
        shutil.copyfile(path, destination)
        checked_file(destination, digest)
    report["dvol"]["currencies"] = archive["dvol"]["currencies"]
    report["native"] = []
    for path in sorted(cache.glob("deribit_native_ticker_*_coverage.json")):
        meta = load_json(path)
        if meta["date"] not in calendar:
            continue
        ticker_path = cache / f"deribit_native_ticker_{meta['date']}.parquet"
        native = dict(metadata=cache_file(path), ticker=checked_file(ticker_path, meta))
        files = [(path, native["metadata"]), (ticker_path, native["ticker"])]
        if meta.get("native_tape"):
            tape = cache / f"deribit_native_tape_{meta['date']}.parquet"
            native["tape"] = checked_file(tape, meta["native_tape"])
            files.append((tape, native["tape"]))
        for original, digest in files:
            destination = staged / original.name
            shutil.copyfile(original, destination)
            checked_file(destination, digest)
        report["native"].append(native)
    return report


def load_probe(path: Path) -> tuple[dict, dict]:
    report = load_json(path)
    statuses = {}
    for row in report["trade_checks"]:
        if row.get("window"):
            window = tuple(row["window"].split("/"))
            if window in statuses or row["status"] not in {"observed_trade", "empty_unverified", "request_error"}:
                raise ValueError(f"Invalid or duplicate exact-window probe {window}")
            statuses[window] = row
    return statuses, dict(metadata=cache_file(path), series=report["series"], source_docs=report["source_docs"])


def source_limits(states, exact, replay_dates, uwa_metadata):
    """Record tested source access gaps. Positive, invalid and untested windows stay outstanding."""
    missing = []
    for row in states:
        window = key(row)
        probe = exact.get(window)
        if row["archived"] or not probe or probe["status"] != "empty_unverified":
            continue
        day, currency, kind, hours = window
        lower, upper = [milliseconds(date.fromisoformat(day), int(hour)) for hour in hours.split("-")]
        if (probe["start_timestamp"], probe["end_timestamp"], probe["method"]) != (lower, upper - 1, TRADE_METHOD):
            raise ValueError(f"Exact availability request bounds differ from {window}")
        if day >= str(TARDIS_START) and day.endswith("-01") and day not in replay_dates:
            continue  # The eligible public capture has not been checked yet.
        if not uwa_metadata and (currency, kind) == ("BTC", "option") and UWA_DEPOSIT_RANGE[0] <= day <= UWA_DEPOSIT_RANGE[1]:
            continue  # A published deposit covers this market/date and still needs to be examined.
        raw = Path(probe["raw"])
        if not raw.is_file():
            continue
        with gzip.open(raw, "rb") as handle:
            response = json.load(handle)["result"]
        if response["trades"] or response["has_more"] is not False:
            raise ValueError(f"Availability request is not an empty archive response: {raw}")
        if day < str(TARDIS_START):
            tardis = "Tardis's documented collection starts on 2019-03-30."
        elif not day.endswith("-01"):
            tardis = "The public Tardis entitlement covers the first day of each UTC calendar month."
        else:
            tardis = "The checked Tardis replay did not establish full window coverage."
        if (uwa_metadata and (currency, kind) == ("BTC", "option") and
                uwa_metadata["first_date"] <= day <= uwa_metadata["last_date"]):
            uwa = f"The UWA research archive supplied {row['uwa_rows']} saved options fills for this window."
        else:
            uwa = "The available UWA archive is for BTC options in its deposited 2016–2020 period."
        missing.append(dict(zip(WINDOW_FIELDS, window)) | {
            "reason": "Full coverage was unavailable from the checked public archive sources.",
            "evidence": (f"Deribit exact-window response {raw} SHA-256 {cache_file(raw)['sha256']} was empty. "
                         f"{tardis} {uwa} {UWA_DOI} {SOURCES['tardis_coverage']} {SOURCES['tardis_entitlement']}")})
    return missing


def write_tables(staged, states, windows):
    state_by_window = {key(row): row for row in states}
    cohorts = defaultdict(Counter)
    with (staged / COVERAGE_FILE).open("w", encoding="utf-8", newline="") as output:
        fields = (*WINDOW_FIELDS, "status", "rows", "sequence_gaps", "reason", "evidence", *SOURCE_FIELDS)
        writer = csv.DictWriter(output, fields, extrasaction="ignore")
        writer.writeheader()
        for window in windows:
            state = state_by_window[key(window)]
            day, currency, kind, hours = key(window)
            era = "two_year_comparison" if state["comparison_window"] else "historical_extension"
            source = state["source"] or "none"
            cohort = cohorts[day[:4], era, currency, kind, hours, source]
            cohort.update(expected_windows=1, selected_trades=state["rows"])
            cohort[window["status"] + "_windows"] += 1
            writer.writerow(state | window | {"rows": state["rows"]})
    with (staged / "historical_cohorts.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        counts = ("expected_windows", "archived_windows", "archived_empty_windows", "documented_unavailable_windows",
                  "unverified_windows", "selected_trades")
        writer.writerow(("year", "comparison_period", "currency", "kind", "window", "source", *counts))
        for group, cohort in sorted(cohorts.items()):
            writer.writerow((*group, *(cohort[field] for field in counts)))


def assemble(cache: Path, staged: Path, config_path: Path, probe_path: Path, unavailable_path: Path | None,
             replay_dir: Path, replay_raw: Path, *, exact_path: Path | None = None, uwa_path: Path | None = None) -> dict:
    config = yaml.safe_load(config_path.read_bytes())
    config_hash = cache_file(config_path)["sha256"]
    if not historical(config) or config_hash != config_path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("An intact, frozen historical config and SHA-256 sidecar are required")
    sample = config["sample"]
    expected = expected_windows(sample)
    calendar = defaultdict(set)
    for window in expected:
        calendar[window[0]].add(window)
    if not calendar:
        raise ValueError("The frozen config contains no Wednesday windows")
    comparison_path = config_path.parent / Path(config["historical"]["comparison_config"]).name
    comparison = yaml.safe_load(comparison_path.read_bytes())["sample"]
    probe, probe_metadata = load_probe(probe_path)
    exact, exact_metadata = load_probe(exact_path) if exact_path else ({}, None)
    uwa, uwa_metadata = read_uwa(uwa_path, expected) if uwa_path else ({}, None)
    original_manifest = cache / "deribit_coverage.json"
    archive = load_json(original_manifest)
    original_path = cache / "deribit_trades.parquet"
    checked_file(original_path, archive["trades"])
    metadata = window_metadata(archive["trades"]["windows"], original_manifest)
    if (sum(meta["rows"] for meta in metadata.values()) != archive["trades"]["rows"] or
            sum(meta["archived"] for meta in metadata.values()) != archive["trades"]["archived_windows"] or
            len(metadata) != archive["trades"]["expected_windows"]):
        raise ValueError("Official archive manifest counters do not agree")
    official_by_day = defaultdict(dict)
    for window, record in metadata.items():
        official_by_day[window[0]][window] = record
    auxiliary = copy_auxiliary(cache, staged, archive, sample, set(calendar))
    source_inputs = dict(official=dict(manifest=cache_file(original_manifest), trade_file=cache_file(original_path)),
                         probe=probe_metadata, exact_probe=exact_metadata, uwa=uwa_metadata, replay={}, auxiliary=auxiliary,
                         comparison_config=cache_file(comparison_path))
    official = ds.dataset(original_path, format="parquet")
    output = staged / "deribit_trades.parquet"
    empty = trade_schema().empty_table()
    states = []
    seen_ids = set()
    with pq.ParquetWriter(output, trade_schema(), compression="zstd") as writer:
        for day, slots in sorted(calendar.items()):
            declared = official_by_day[day]
            left = {}
            if any(row["rows"] for row in declared.values()):
                table = official.to_table(filter=ds.field("date") == date.fromisoformat(day))
                left = split_trades(table, declared, day, original_path)
            right, replay, replay_meta = read_replay(replay_dir / f"{day}.parquet", replay_raw, day, slots)
            if replay_meta:
                source_inputs["replay"][day] = replay_meta
            for window in sorted(slots):
                tested = exact.get(window) or probe.get(window, {})
                chosen, info = combine_window(window, left.get(window, empty), right.get(window, empty),
                                              declared.get(window, {}), replay.get(window), tested.get("status"))
                if uwa_metadata:
                    chosen = add_uwa(chosen, info, uwa.get(window, empty), native_ids=uwa_metadata["venue_trade_ids"])
                info["comparison_window"] = comparison["start_date"] <= day <= comparison["end_date"]
                states.append(info)
                if chosen.num_rows:
                    ids = set(chosen["trade_id"].to_pylist())
                    # Prefix by currency because Deribit assigns IDs per settlement market.
                    ids = {window[1] + ":" + trade_id for trade_id in ids}
                    if seen_ids.intersection(ids):
                        raise ValueError(f"Duplicate trade IDs across historical windows, including {window}")
                    seen_ids.update(ids)
                    writer.write_table(chosen)
    trades = dict(**cache_file(output), start=min(calendar), end=max(calendar), expected_windows=len(expected),
                  archived_windows=sum(row["archived"] for row in states), rows=sum(row["rows"] for row in states),
                  windows=states)
    combined = dict(schema_version=1, complete=trades["archived_windows"] == len(expected),
                    source_inputs=source_inputs, trades=trades, dvol=archive["dvol"])
    combined_path = staged / "deribit_coverage.json"
    dump_json(combined_path, combined)
    archive_hash = cache_file(combined_path)["sha256"]
    availability = dict(schema_version=1, config_sha256=config_hash, deribit_coverage_sha256=archive_hash,
                        unavailable_windows=source_limits(states, exact, source_inputs["replay"], uwa_metadata))
    if unavailable_path is not None:
        supplied = load_json(unavailable_path)
        supplied_windows = {key(row) for row in supplied["unavailable_windows"]}
        derived = [row for row in availability["unavailable_windows"] if key(row) not in supplied_windows]
        availability["unavailable_windows"] = supplied["unavailable_windows"] + derived
        availability["evidence_file"] = cache_file(unavailable_path)
    status, counts, rows = archive_coverage(sample, combined, availability, config_sha256=config_hash,
                                            deribit_coverage_sha256=archive_hash)
    availability.update(status=status, counts=counts, probe_report=probe_metadata["metadata"],
                        source_counts=dict(Counter(row["source"] or "none" for row in states)))
    dump_json(staged / AVAILABILITY_FILE, availability)
    write_tables(staged, states, rows)
    return availability


def build_cache(data_dir: Path, config: Path, probe: Path, unavailable: Path | None = None,
                *, target: Path | None = None, exact: Path | None = None, uwa: Path | None = None) -> dict:
    cache = data_dir / "cache"
    output = target or cache / "historical"
    if output.resolve() == cache.resolve():
        raise ValueError("The historical cache must be separate from the original market cache")
    output.parent.mkdir(parents=True, exist_ok=True)
    original_archive = data_dir / "raw" / "deribit"
    original_archive.mkdir(parents=True, exist_ok=True)
    with (output.parent / ".historical_build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (original_archive / ".cache.lock").open("a") as original_lock, TemporaryDirectory(
                prefix=".historical-build-", dir=output.parent) as temp:
            fcntl.flock(original_lock, fcntl.LOCK_SH)
            staged = Path(temp)
            availability = assemble(cache, staged, config, probe, unavailable,
                                    cache / "replay_history", data_dir / "raw" / "tardis_history",
                                    exact_path=exact, uwa_path=uwa)
            if output.exists():
                # Publish coverage last so readers can reject a concurrent mixed snapshot by hash.
                for path in sorted(staged.iterdir(), key=lambda p: p.name == "deribit_coverage.json"):
                    path.replace(output / path.name)
            else:
                staged.rename(output)
    return availability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=HISTORICAL_CONFIG)
    parser.add_argument("--probe-report", type=Path, default=Path("results/data_audit/history_probe.json"))
    parser.add_argument("--unavailable-evidence", type=Path,
                        help="Source-supported window records with reason and evidence for the frozen calendar")
    parser.add_argument("--early-exact-probe", type=Path,
                        help="Separate historical exact-window probe with the archived raw responses")
    parser.add_argument("--uwa", type=Path, help="Original Hoang–Baur RDS or CSV and sibling SHA-256 file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = build_cache(args.data_dir, args.config, args.probe_report, args.unavailable_evidence,
                         target=args.output, exact=args.early_exact_probe, uwa=args.uwa)
    print(json.dumps(dict(status=result["status"], **result["counts"], source_counts=result["source_counts"]), indent=2))


if __name__ == "__main__":
    main()
