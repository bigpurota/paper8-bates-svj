"""Freeze the post-request historical design and classify each scheduled archive window."""

import argparse
import csv
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
COMPARISON_CONFIG = Path("docs/preregistration/config_pre_btc.yaml")
HISTORICAL_CONFIG = Path("docs/preregistration/config_historical.yaml")
HISTORICAL_CACHE = Path("data/cache/historical")
HISTORICAL_LABEL = "historical_post_request"
AVAILABILITY_FILE = "historical_availability.json"
COVERAGE_FILE = "archive_windows.csv"
FIELDS_BY_YEAR_FILE = "historical_fields_by_year.csv"
WINDOW_FIELDS = ("date", "currency", "kind", "window")
HISTORICAL_READY = {"historical_complete", "historical_documented_gaps"}
KNOWN_SIMULATION_DESIGN = "original_two_year_panel_known_design_validation"


def historical(config):
    return config.get("historical", {}).get("design") == HISTORICAL_LABEL


def market_cache(root, config, override=None):
    if override is not None:
        return Path(override).resolve()
    return root / (HISTORICAL_CACHE if historical(config) else Path("data/cache"))


def require_separate_result(manifest_path, config):
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (previous.get("sample_design") == HISTORICAL_LABEL) != historical(config):
            raise ValueError(f"Choose a separate RUN_ID for the historical design: {manifest_path.parent}")


def scheduled_wednesdays(sample):
    start, end = (date.fromisoformat(sample[key]) for key in ("start_date", "end_date"))
    first = start + timedelta(days=(2 - start.weekday()) % 7)
    return [first + timedelta(weeks=i) for i in range((end - first).days // 7 + 1)]


def historical_snapshot(base, start, end, availability_evidence):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    comparison = base["sample"]
    if (first.weekday() != 2 or last.weekday() != 2 or first >= date.fromisoformat(comparison["start_date"])
            or last < date.fromisoformat(comparison["end_date"])):
        raise ValueError("The historical design requires Wednesday bounds that contain and extend the comparison period backward")
    if not isinstance(availability_evidence, str) or not availability_evidence.strip():
        raise ValueError("Record the source evidence used to freeze the historical bounds")
    config = deepcopy(base)
    sample = config["sample"]
    sample.update(start_date=first.isoformat(), end_date=last.isoformat())
    calendar = scheduled_wednesdays(sample)
    sample["moneyness"]["sigma_atm_calibration"]["final_wednesday_inclusive"] = calendar[len(calendar) // 2 - 1].isoformat()
    config["historical"] = {"design": HISTORICAL_LABEL, "comparison_config": COMPARISON_CONFIG.as_posix(),
                            "availability_evidence": availability_evidence.strip()}
    return config


def check_historical_snapshot(config, base):
    sample = config["sample"]
    evidence = config.get("historical", {}).get("availability_evidence")
    expected = historical_snapshot(base, sample["start_date"], sample["end_date"], evidence)
    if config != expected:
        raise ValueError("The historical snapshot changes the frozen comparison design beyond its calendar and ATM cutoff")


def _window_key(row):
    return tuple(row[name] for name in WINDOW_FIELDS)


def expected_windows(sample):
    currencies = (sample["primary_currency"], sample["robustness_currency"])
    windows = ("-".join(clock.split(":")[0] for clock in sample[key])
               for key in ("primary_window", "robustness_window"))
    labels = tuple(windows)
    return {(day.isoformat(), currency, kind, window) for day in scheduled_wednesdays(sample)
            for currency in currencies for kind in ("option", "future") for window in labels}


def archive_coverage(sample, archive, availability=None, *, config_sha256=None, deribit_coverage_sha256=None):
    expected = expected_windows(sample)
    trade_meta = archive.get("trades", {})
    archived = {}
    observed_windows = {}
    for row in trade_meta.get("windows", ()):
        key = _window_key(row)
        if key in observed_windows:
            raise ValueError(f"Duplicate Deribit archive window {key}")
        rows = row.get("rows") if row.get("archived") is True else row.get("rows", 0)
        sequence_gaps = row.get("missing_seq_in_observed_ranges", 0)
        if any(type(value) is not int or value < 0 for value in (rows, sequence_gaps)):
            raise ValueError(f"Invalid observation or sequence gap count for {key}")
        detail = {"rows": rows, "source": row.get("source"), "source_state": row.get("source_state"),
                  "sequence_gaps": sequence_gaps}
        observed_windows[key] = detail
        if row.get("archived") is True and key in expected:
            archived[key] = detail

    documented = {}
    if availability is not None:
        if (availability.get("schema_version") != 1 or not config_sha256 or not deribit_coverage_sha256
                or availability.get("config_sha256") != config_sha256
                or availability.get("deribit_coverage_sha256") != deribit_coverage_sha256):
            raise ValueError("Historical availability evidence differs from the frozen config or Deribit cache snapshot")
        for row in availability["unavailable_windows"]:
            key = _window_key(row)
            if key not in expected or key in archived or key in documented:
                raise ValueError(f"Unexpected or duplicate historical availability record {key}")
            detail = {name: row.get(name) for name in ("reason", "evidence")}
            if any(not isinstance(value, str) or not value.strip() for value in detail.values()):
                raise ValueError(f"Missing source evidence for unavailable historical window {key}")
            documented[key] = detail

    unverified = expected.difference(archived, documented)
    archived_empty = sum(record["rows"] == 0 for record in archived.values())
    sequence_gap_windows = sum(bool(record["sequence_gaps"]) for record in archived.values())
    rows = []
    for key in sorted(expected):
        detail = documented.get(key, {})
        if key in archived:
            observed = archived[key]
            if observed["sequence_gaps"]:
                status = "archived_with_sequence_gaps"
            else:
                status = "archived" if observed["rows"] else "archived_empty"
        else:
            status = "documented_unavailable" if detail else "unverified"
        rows.append(dict(zip(WINDOW_FIELDS, key)) | {"status": status} | observed_windows.get(key, {}) | detail)
    ready = any(observed_windows.get(key, {}).get("rows", 0) for key in expected) and not unverified
    counts = {"scheduled_wednesdays": len(scheduled_wednesdays(sample)), "expected_windows": len(expected),
              "archived_windows": len(archived), "archived_empty_windows": archived_empty,
              "archived_windows_with_sequence_gaps": sequence_gap_windows,
              "documented_partial_windows_with_rows": sum(bool(observed_windows.get(key, {}).get("rows")) for key in documented),
              "documented_unavailable_windows": len(documented), "unverified_windows": len(unverified)}
    status = "preliminary"
    if ready:
        status = "historical_documented_gaps" if documented or sequence_gap_windows else "historical_complete"
    return status, counts, rows


def write_coverage(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, [*WINDOW_FIELDS, "status", "rows", "source", "source_state",
                                         "sequence_gaps", "reason", "evidence"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="First Wednesday supported by the historical source review")
    parser.add_argument("--end", required=True, help="Final Wednesday in the historical sample")
    parser.add_argument("--availability-evidence", required=True, help="Reference to the source review that fixed these bounds")
    args = parser.parse_args()
    path = ROOT / HISTORICAL_CONFIG
    checksum = path.with_suffix(".sha256")
    if path.exists() or checksum.exists():
        parser.exit(1, "A historical snapshot already exists. Preserve it and record any amendment separately.\n")
    base = yaml.safe_load((ROOT / COMPARISON_CONFIG).read_text(encoding="utf-8"))
    try:
        config = historical_snapshot(base, args.start, args.end, args.availability_evidence)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    data = yaml.safe_dump(config, sort_keys=False).encode()
    with path.open("xb") as output:
        output.write(data)
    checksum.write_text(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n", encoding="utf-8")
    print(f"Historical freeze written to {path.relative_to(ROOT)} and {checksum.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
