import csv
import gzip
from datetime import date, datetime, timedelta, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from src.data_deribit import CURRENCIES, KINDS, WINDOWS, cache_file, milliseconds, trade_schema
from src.history_cache import OFFICIAL, REPLAY, build_cache, dump_json, load_json


EARLY = date(2019, 5, 1)
RECENT = date(2019, 5, 8)


def trade(day, trade_id, *, kind="option", seq=1, price=0.005):
    stamp = milliseconds(day, 14) + seq
    return dict(currency="BTC", kind=kind, window="14-17", date=day, timestamp=stamp, timestamp_utc=stamp,
                trade_id=trade_id, instrument_name="BTC-28JUN19-5000-C" if kind == "option" else "BTC-28JUN19",
                price=price, trade_seq=seq, settlement="inverse")


def windows(day, rows, **extra):
    return [dict(date=str(day), currency=currency, kind=kind, window=f"{first:02d}-{last:02d}",
                 rows=sum(r["kind"] == kind and r["currency"] == currency and
                          r["window"] == f"{first:02d}-{last:02d}" and r["date"] == day for r in rows),
                 archived=True, missing_seq_in_observed_ranges=0, **extra)
            for currency in CURRENCIES for kind in KINDS for first, last in WINDOWS]


def write_trades(path, rows):
    pq.write_table(pa.Table.from_pylist(rows, schema=trade_schema()), path)
    return cache_file(path)


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    cache = data / "cache"
    cache.mkdir(parents=True)
    raw_replay = data / "raw" / "tardis_history" / str(EARLY)
    raw_replay.mkdir(parents=True)
    replay_path = cache / "replay_history" / f"{EARLY}.parquet"
    replay_path.parent.mkdir()
    same_trade = trade(EARLY, "1")
    old_futures = [trade(EARLY, "2", kind="future"), trade(EARLY, "3", kind="future", seq=3)]
    replay_rows = [same_trade, *old_futures]
    replay_windows = windows(EARLY, replay_rows, source=REPLAY)
    for row in replay_windows:
        if (row["currency"], row["kind"], row["window"]) == ("BTC", "future", "14-17"):
            row["missing_seq_in_observed_ranges"] = 1
    slices = []
    for first, last in WINDOWS:
        midnight = datetime.combine(EARLY, datetime.min.time(), tzinfo=timezone.utc)
        for offset in range(first * 60, last * 60 + 1, 10):
            stamp = midnight + timedelta(minutes=offset)
            path = raw_replay / f"{offset}.ndjson.gz"
            path.write_bytes(gzip.compress(b"test", mtime=0))
            slices.append(cache_file(path) | dict(raw_file=path.name, params={"from": stamp.isoformat(),
                                              "sliceSize": 10, "filters": '[{"channel":"trades"}]'}))
            del slices[-1]["file"]
    dump_json(replay_path.with_suffix(".json"), dict(output=write_trades(replay_path, replay_rows),
              windows=replay_windows, source_slices=slices))
    original_rows = [same_trade, trade(RECENT, "4")]
    original_windows = windows(EARLY, original_rows) + windows(RECENT, original_rows)
    trade_meta = dict(**write_trades(cache / "deribit_trades.parquet", original_rows), rows=2,
                      expected_windows=16, archived_windows=16, windows=original_windows)
    dvol_day = date(2021, 3, 24)
    path = cache / "deribit_dvol.parquet"
    pq.write_table(pa.table({"currency": ["BTC"], "date": [dvol_day]}), path)
    dvol_meta = dict(**cache_file(path), currencies={"BTC": dict(rows=1, first_date=str(dvol_day), last_date=str(dvol_day))})
    dump_json(cache / "deribit_coverage.json", dict(trades=trade_meta, dvol=dvol_meta))
    path = cache / "fred.parquet"
    old = date(2019, 4, 30)
    pq.write_table(pa.table({"series": ["DTB3"], "date": [old], "value": [2.38]}), path)
    digest = cache_file(path)
    dump_json(cache / "fred_coverage.json", dict(cache_file=digest["file"], cache_sha256=digest["sha256"],
              cache_bytes=digest["bytes"], complete=True, series={"DTB3": dict(row_count=1, observation_count=1,
              first_observation=str(old), last_observation=str(old))}))
    sample = dict(primary_currency="BTC", robustness_currency="ETH", start_date=str(EARLY), end_date=str(RECENT),
                  primary_window=["14:00", "17:00"], robustness_window=["08:00", "11:00"], rate_series="DTB3")
    historical = tmp_path / "config_historical.yaml"
    comparison = tmp_path / "config_comparison.yaml"
    historical.write_text(yaml.safe_dump(dict(sample=sample, historical=dict(design="historical_post_request",
                                                                              comparison_config=comparison.name))))
    historical.with_suffix(".sha256").write_text(cache_file(historical)["sha256"] + "  config_historical.yaml\n")
    comparison.write_text(yaml.safe_dump(dict(sample=sample | {"start_date": str(RECENT)})))
    probe = tmp_path / "history_probe.json"
    dump_json(probe, dict(trade_checks=[dict(window=f"{EARLY}/ETH/option/14-17", status="empty_unverified")],
                          series={}, source_docs={}))
    return data, historical, probe


def test_assemble_records_overlap_gaps_and_fred_previous_day(dataset):
    data, config, probe = dataset
    summary = build_cache(data, config, probe)
    target = data / "cache" / "historical"
    assert summary["status"] == "preliminary"
    assert summary["counts"]["expected_windows"] == 16
    assert summary["counts"]["archived_windows"] == 2
    assert summary["counts"]["archived_empty_windows"] == 0
    assert summary["counts"]["unverified_windows"] == 14
    assert not summary["unavailable_windows"]
    trades = pq.read_table(target / "deribit_trades.parquet")
    assert set(trades["trade_id"].to_pylist()) == {"1", "2", "3", "4"}
    archive = load_json(target / "deribit_coverage.json")
    assert archive["source_inputs"]["auxiliary"]["fred"]["preceding_first_wednesday"] == "2019-04-30"
    options = next(row for row in archive["trades"]["windows"] if row["rows"] and row["date"] == str(EARLY)
                   and row["kind"] == "option")
    assert options["shared_trade_ids"] == 1 and options["source"] == OFFICIAL
    with (target / "archive_windows.csv").open() as report:
        rows = list(csv.DictReader(report))
    futures = next(row for row in rows if row["source"] == REPLAY and row["rows"] == "2")
    assert futures["status"] == "unverified" and futures["sequence_gaps"] == "1"
    assert any(row["probe_status"] == "empty_unverified" for row in rows)
    with (target / "historical_cohorts.csv").open() as report:
        assert {r["comparison_period"] for r in csv.DictReader(report)} == {"historical_extension", "two_year_comparison"}
    assert build_cache(data, config, probe) == summary


def test_assemble_rejects_conflicting_official_replay_trade(dataset):
    data, config, probe = dataset
    path = data / "cache" / "replay_history" / f"{EARLY}.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["price"] = 0.006
    manifest = load_json(path.with_suffix(".json"))
    manifest["output"] = write_trades(path, rows)
    dump_json(path.with_suffix(".json"), manifest)
    with pytest.raises(ValueError, match="Conflicting overlapping trade"):
        build_cache(data, config, probe)
    assert not (data / "cache" / "historical").exists()


def test_assemble_rejects_changed_raw_replay(dataset):
    data, config, probe = dataset
    path = next((data / "raw" / "tardis_history" / str(EARLY)).glob("*.gz"))
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="does not match archived metadata"):
        build_cache(data, config, probe)


def test_uwa_csv_fallback_has_no_venue_iv_and_records_source_limit(dataset):
    data, config, probe = dataset
    uwa = data / "Deribit_w_IV.csv"
    stamp = milliseconds(RECENT, 8) + 60_000
    uwa.write_text("timestamp,price,instrument_name,index_price,direction,amount,iv_Tbill\n"
                   f"{stamp},0.01,BTC-28JUN19-5000-C,6000,buy,0.2,57.5\n")
    uwa.with_suffix(".csv.sha256").write_text(cache_file(uwa)["sha256"] + "  Deribit_w_IV.csv\n")
    raw = data / "exact.json.gz"
    raw.write_bytes(gzip.compress(b'{"result":{"trades":[],"has_more":false}}', mtime=0))
    exact = data / "early_exact_windows.json"
    windows = [(RECENT, "BTC", "option"), (RECENT, "BTC", "future")]
    dump_json(exact, dict(series={}, source_docs={}, trade_checks=[
        dict(window=f"{day}/{currency}/{kind}/08-11", status="empty_unverified", raw=str(raw),
             method="get_last_trades_by_currency_and_time", start_timestamp=milliseconds(day, 8),
             end_timestamp=milliseconds(day, 11) - 1) for day, currency, kind in windows]))
    report = build_cache(data, config, probe, exact=exact, uwa=uwa)
    assert report["counts"]["documented_unavailable_windows"] == 2
    assert report["counts"]["documented_partial_windows_with_rows"] == 1
    target = data / "cache" / "historical"
    observed = next(row for row in pq.read_table(target / "deribit_trades.parquet").to_pylist()
                    if row["trade_id"].startswith("uwa:"))
    assert observed["trade_id"] == "uwa:1" and observed["iv"] is None and observed["trade_seq"] is None
    assert not load_json(target / "deribit_coverage.json")["source_inputs"]["uwa"]["venue_trade_ids"]


def test_uwa_original_rds_uses_fields_by_instrument(dataset, monkeypatch):
    import sys
    from types import SimpleNamespace

    import pandas as pd

    data, config, probe = dataset
    path = data / "Deribit_BTC_option_all.rds"
    path.write_bytes(b"mock archived R list of data frames")
    path.with_suffix(".rds.sha256").write_text(cache_file(path)["sha256"] + "  Deribit_BTC_option_all.rds\n")
    symbol = "BTC-28JUN19-5000-C"
    row = dict(trade_id="5000", instrument_name=symbol, timestamp=milliseconds(RECENT, 8), trade_seq=903,
               price=0.005, index_price=6000, amount=0.2, direction="buy", iv=58.02, tick_direction=1)
    monkeypatch.setitem(sys.modules, "rdata", SimpleNamespace(read_rds=lambda _: {symbol: pd.DataFrame([row])}))
    report = build_cache(data, config, probe, uwa=path)
    assert report["counts"]["archived_windows"] == 3
    tape = pq.read_table(data / "cache" / "historical" / "deribit_trades.parquet").to_pylist()
    original = next(row for row in tape if row["trade_id"] == "5000")
    assert original["iv"] == 58.02 and original["trade_seq"] == 903 and original["tick_direction"] == 1
