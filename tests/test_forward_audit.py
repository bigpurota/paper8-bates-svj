import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from scipy.special import ndtr

from src.data_deribit import trade_schema
from src.forward_audit import (
    NATIVE_DESIGN, PRIMARY, _decision, _partition_reports, _reference_check, crossfit, imply_forward,
    match_futures, match_native_tickers, parent_units, run,
)
from src.panel import OPTION_FIELDS, black76, iv_audit

CONFIG = Path("config.yaml")
AMENDMENT = Path("docs/preregistration/forward_amendment.yaml")


def coin_premium(forward, strike, years, sigma_decimal, call, divisor, rate):
    vol = sigma_decimal * np.sqrt(years)
    d1 = np.log(forward / strike) / vol + vol / 2
    sign = 1 if call else -1
    return np.exp(-rate * years) * sign * (forward * ndtr(sign * d1)
                                           - strike * ndtr(sign * (d1 - vol))) / divisor


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("rate", [0.0, 0.045])
def test_inverse_price_units_and_candidate_conventions(call, normalized, rate):
    forward, strike, spot, years = 93_521.0, 103_000.0, 92_000.0, 0.23
    premium = coin_premium(forward, strike, years, 0.642, call, forward if normalized else spot, rate)
    observed = imply_forward(premium, strike, years, 64.2, call, index_price=spot, rate=rate,
                             divide_by_forward=normalized)
    np.testing.assert_allclose(observed, forward, rtol=2e-13)
    wrong_units = imply_forward(premium, strike, years, 0.642, call, index_price=spot, rate=rate,
                                divide_by_forward=normalized)
    assert abs(wrong_units - forward) > 1000


def test_invalid_premiums_and_zero_iv_are_distinct():
    prices = imply_forward([1, 0, np.nan, 0.01], 100, 0.1, [60, 60, 60, 0], True, index_price=np.nan)
    assert np.isnan(prices[:3]).all()
    assert prices[-1] == pytest.approx(100 / (1 - 0.01))
    put_over_bound = imply_forward(1, 100, 0.1, 35, False, index_price=100, divide_by_forward=False)
    assert np.isnan(put_over_bound)


def test_strict_iv_threshold_and_uninvertible_misses_with_available_forward():
    iv = 60.0
    cutoff = 0.05
    prices = black76(1, .2, np.array([iv - cutoff, iv - cutoff + .00001,
                                      iv + cutoff - .00001, iv + cutoff]) / 100, 0, True)
    options = pd.DataFrame(dict(price=[*prices, 2.0], strike=100., years=.2,
                                is_call=True, eligible=True, iv=iv, implied_forward_primary=100.))
    rows = _reference_check(options, pd.Series(100., index=options.index), cutoff)
    assert rows["covered"].all()
    assert rows["matches"].tolist() == [False, True, True, False, False]
    assert rows["inverted"].tolist() == [True, True, True, True, False]


def test_crossfit_excludes_all_connected_legs_and_counts_events_once():
    options = pd.DataFrame(dict(
        currency="BTC", date="2025-01-08", expiry="2025-03-28",
        utc_minute=[1, 1, 1, 1, 1, 1, 1, 1, 2],
        trade_id=list("abcdefghi"),
        block_trade_id=["b", None, "b", None, None, None, None, None, None],
        combo_id=[None, "instrument", "instrument", None, None, None, None, "instrument", None],
        combo_trade_id=[None, "c", "c", None, None, None, None, None, None],
    ))
    options["parent_id"] = parent_units(options)
    assert options.loc[0:2, "parent_id"].nunique() == 1
    assert pd.isna(options.loc[7, "parent_id"])
    fwd = pd.Series([50, 60, 1000, 110, 130, 170, np.nan, 900, 200])
    predictions = crossfit(options, fwd, 2)
    np.testing.assert_allclose(predictions.loc[:2, "crossfit_forward"], 130)
    assert predictions.loc[3, "crossfit_forward"] == 130
    assert predictions.loc[6, "crossfit_forward"] == 120  # Own IV unavailable; four peer events.
    assert predictions.loc[6, "peer_parents"] == 4
    assert predictions.loc[7:, "crossfit_forward"].isna().all()
    fwd.loc[:2] *= 100
    changed = crossfit(options, fwd, 2)
    np.testing.assert_array_equal(changed.loc[:2, "crossfit_forward"], predictions.loc[:2, "crossfit_forward"])
    assert crossfit(options, fwd, 4).loc[:5, "crossfit_forward"].isna().all()


def test_futures_match_preserves_mark_and_execution_and_rejects_mismatches():
    base = {"currency": "BTC", "date": "2025-01-08", "window": "14-17", "expiry": "2025-03-28"}
    options = pd.DataFrame([{**base, "timestamp": ms} for ms in (10_000, 7000, 6000, 5999)])
    futures = pd.DataFrame([
        dict(base, timestamp=9000, trade_seq=2, trade_id="two", instrument_name="BTC-Q", price=101, mark_price=111),
        dict(base, timestamp=9000, trade_seq=1, trade_id="one", instrument_name="BTC-Q", price=102, mark_price=112),
        dict(base, timestamp=11_000, trade_seq=3, trade_id="three", instrument_name="BTC-Q", price=103, mark_price=113),
        dict(base, timestamp=10_000, trade_seq=4, trade_id="wrong-currency", instrument_name="ETH-Q", price=1,
             mark_price=1, currency="ETH"),
        dict(base, timestamp=10_000, trade_seq=5, trade_id="wrong-expiry", instrument_name="BTC-X", price=1,
             mark_price=1, expiry="2025-06-27"),
    ])
    matched = match_futures(options, futures, 3)
    shuffled = match_futures(options, futures.sample(frac=1, random_state=10), 3)
    pd.testing.assert_frame_equal(shuffled, matched)
    assert matched.loc[0, "future_trade_id"] == "one"
    assert matched.loc[0, "future_time_tie"]
    assert matched.loc[0, "future_trade"] == 102
    assert matched.loc[0, "future_mark"] == 112
    assert matched.loc[0, "future_mark_latest"] == 113
    assert matched.loc[0, "future_mark_median"] == 111.5
    assert matched.loc[2, "future_lag_ms"] == 3000
    assert np.isnan(matched.loc[3, "future_timestamp"])


def test_native_ticks_require_instrument_and_same_index_and_unambiguous_time():
    options = pd.DataFrame(dict(instrument_name=["BTC-C"] * 4, timestamp=[1000, 2000, 3005, 4000],
                                index_price=[95.0] * 4))
    ticks = pd.DataFrame(dict(instrument_name=["BTC-C"] * 6 + ["BTC-P"],
                              timestamp=[1000, 1000, 2000, 2000, 3000, 4000, 4000],
                              index_price=[95.0] * 5 + [96.0, 95.0],
                              underlying_price=[100.0, 100.0, 100.0, 101.0, 102.0, 103.0, 103.0]))
    result = match_native_tickers(options, ticks)
    assert result.loc[0, "native_ticker_exact"] == 100
    assert result.loc[1, "native_ticker_ambiguous"]
    assert np.isnan(result.loc[1, "native_ticker_exact"])
    assert np.isnan(result.loc[2, "native_ticker_exact"])
    assert result.loc[2, "native_ticker_10ms"] == 102
    assert np.isnan(result.loc[3, "native_ticker_10ms"])


@pytest.mark.parametrize("historical_run", [False, True])
def test_dated_native_replay_only_fills_windows_without_cached_observations(tmp_path, historical_run):
    data = tmp_path / "cache"
    data.mkdir()
    sample = yaml.safe_load(CONFIG.read_text())
    sample["sample"].update(start_date="2025-01-01", end_date="2025-01-08")
    if historical_run:
        sample["historical"] = {"design": "historical_post_request"}
    config = tmp_path / "design.yaml"
    config.write_text(yaml.safe_dump(sample))
    raw = pd.DataFrame(synthetic_archive()).loc[lambda rows: rows["kind"].eq("option")].copy()
    cached = raw.loc[raw["date"].astype(str).le("2025-01-08" if historical_run else "2025-01-01")]
    path = data / "deribit_trades.parquet"
    pq.write_table(pa.Table.from_pylist(cached.to_dict("records"), schema=trade_schema()), path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    coverage = dict(complete=False, trades=dict(sha256=sha, rows=len(cached), windows=[
        dict(date="2025-01-01", currency="BTC", window="14-17", kind="option", archived=True, rows=24,
             source="deribit_history_api"),
    ]))
    if historical_run:
        coverage["trades"]["windows"].append(dict(date="2025-01-08", currency="BTC", window="14-17", kind="option",
                                                   archived=False, rows=24, source="tardis_public_replay"))
    (data / "deribit_coverage.json").write_text(json.dumps(coverage))

    def parquet(name, frame):
        path = data / name
        frame.to_parquet(path, index=False)
        return dict(file=name, rows=len(frame), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    for date in ("2025-01-01", "2025-01-08"):
        day = raw.loc[raw["date"].astype(str).eq(date)]
        ticks = day[["instrument_name", "timestamp", "index_price"]].copy()
        minute = pd.to_datetime(ticks["timestamp"], unit="ms", utc=True).dt.minute
        ticks["underlying_price"] = 88_000 + minute * 7.0
        native_meta = parquet(f"deribit_native_ticker_{date}.parquet", ticks)
        native_meta["native_tape"] = parquet(f"deribit_native_tape_{date}.parquet", day)
        (data / f"deribit_native_ticker_{date}_coverage.json").write_text(json.dumps(dict(date=date, **native_meta)))
    native_path = tmp_path / "native.yaml"
    native_design = yaml.safe_load(NATIVE_DESIGN.read_text())
    native_design["eligible_dates"] = ["2025-01-01", "2025-01-08"]
    native_path.write_text(yaml.safe_dump(native_design))
    output = run(data, config, AMENDMENT, tmp_path / "report", allow_partial=True, native_design_path=native_path)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["input_sha256"]["config.yaml"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert manifest["native_ticker_days"] == ["2025-01-01", "2025-01-08"]
    assert "deribit_native_tape_2025-01-08.parquet" in manifest["input_sha256"]
    checks = pd.read_csv(output / "checks.csv")
    btc = checks.query("currency == 'BTC' and window == '14-17' and convention == @PRIMARY").set_index("check")
    assert tuple(btc.loc["native_exact", ["eligible", "covered", "matches", "wednesdays"]]) == (48, 48, 48, 2)
    assert btc.loc["native_exact", "status"] == "inconclusive"
    assert btc.loc["crossfit", "eligible"] == (48 if historical_run else 24)
    assert btc.loc["synchronous_mark", "status"] == "inconclusive"
    replay_path = output / "native_ticker_replay.parquet"
    if historical_run:
        assert not replay_path.exists()
        trades = pd.read_parquet(output / "trade_forwards.parquet")
        assert trades["tape_source"].value_counts().to_dict() == {"deribit_history_api": 24, "tardis_public_replay": 24}
    else:
        assert len(pd.read_parquet(replay_path)) == 24


def test_native_gate_requires_each_frozen_date_to_pass_separately():
    dates = ["2025-01-01", "2025-01-08", "2025-01-15", "2025-01-22"]
    sample = yaml.safe_load(CONFIG.read_text())["sample"]
    sample.update(start_date=dates[0], end_date=dates[-1])
    native = yaml.safe_load(NATIVE_DESIGN.read_text())
    native["eligible_dates"] = dates
    amendment = yaml.safe_load(AMENDMENT.read_text())
    rows = pd.DataFrame(dict(currency="BTC", window="14-17", eligible=True, covered=True, inverted=True,
                            error=0.0, date=np.repeat(pd.to_datetime(dates, utc=True), 30),
                            matches=[True] * 118 + [False] * 2))

    def summary(rows):
        reports = {("native_exact", PRIMARY): rows}
        checks, daily, _ = _partition_reports(reports, sample, ["BTC"], amendment, native, {}, 7)
        return checks.iloc[0], daily.loc[daily["window"].eq("14-17"), "status"].tolist()

    overall, each_date = summary(rows)
    assert overall["match_rate"] > .95 and overall["status"] == "fail"
    assert each_date == ["pass", "pass", "pass", "fail"]
    incomplete, _ = summary(rows.iloc[:-1])
    assert incomplete["status"] == "inconclusive"


def synthetic_archive():
    expiry = pd.Timestamp("2025-03-28 08:00:00Z")
    for number, day in enumerate(pd.date_range("2025-01-01", periods=5, freq="W-WED", tz="UTC")):
        for minute in range(6):
            at = day + pd.Timedelta(hours=14, minutes=minute)
            common = dict(expiry=expiry.to_pydatetime(), currency="BTC", date=day.date(), window="14-17",
                          index_price=87_000.0, is_quarterly=True, settlement="inverse")
            duration = (expiry - at).total_seconds() / (365 * 86400)
            stamp = at.value // 10**6
            f = 88_000 + minute * 7
            for i, side in enumerate(["C", "C", "P", "P"]):
                strike, iv = 87_500 + i * 500, 60.0 + i
                yield dict(common, timestamp=stamp, kind="option", trade_id=f"{number}/{minute}/{i}",
                           option_type=side, price=coin_premium(f, strike, duration, iv / 100, side == "C", f, 0),
                           strike=strike, iv=iv, instrument_name=f"BTC-28MAR25-{strike}-{side}")
            # A large execution/mark deviation is deliberate. The final minute has no synchronous future.
            if minute < 5:
                yield dict(common, timestamp=stamp + 3000, kind="future", trade_id=f"{number}/{minute}/f",
                           price=f * 1.01, mark_price=float(f), instrument_name="BTC-28MAR25")


def test_synthetic_audit_partial_and_complete_snapshot(tmp_path):
    import shutil

    data = tmp_path / "cache"
    data.mkdir()
    path = data / "deribit_trades.parquet"
    pq.write_table(pa.Table.from_pylist(list(synthetic_archive()), schema=trade_schema()), path)
    config = yaml.safe_load(CONFIG.read_text())
    config["sample"].update(start_date="2025-01-01", end_date="2025-01-29")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    options = pd.read_parquet(path, columns=OPTION_FIELDS, filters=[("kind", "==", "option")])
    fred = data / "fred.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2024-12-30").date()], "series": ["DTB3"],
                  "value": [5.0]}).to_parquet(fred)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = data / "deribit_coverage.json"
    windows = [dict(date=date, currency=currency, kind=kind, window=window, archived=True)
               for date in ("2025-01-01", "2025-01-08", "2025-01-15", "2025-01-22", "2025-01-29")
               for currency in ("BTC", "ETH") for kind in ("option", "future") for window in ("14-17", "08-11")]
    coverage = dict(complete=False, trades=dict(sha256=sha, rows=145, windows=windows))
    meta.write_text(json.dumps(coverage))
    with pytest.raises(ValueError, match="preliminary"):
        run(data, config_path, AMENDMENT, tmp_path / "partial")
    partial = run(data, config_path, AMENDMENT, tmp_path / "partial", allow_partial=True)
    manifest = json.loads((partial / "manifest.json").read_text())
    assert manifest["decision"] == "inconclusive"
    assert manifest["sample_decision"] == "supported"
    assert manifest["input_sha256"][path.name] == sha
    for name, digest in manifest["output_sha256"].items():
        assert hashlib.sha256((partial / name).read_bytes()).hexdigest() == digest
    assert run(data, config_path, AMENDMENT, partial, allow_partial=True) == partial
    original = pd.read_csv(partial / "data_audit.csv")
    expected = iv_audit(path, fred, options, config["sample"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(original[list(expected.columns)], expected)
    assert original["audit"].eq("original").all()
    row = original.loc[original["population"].eq("all_inverse") &
                       original["forward"].eq("exact_timestamp_future_mark_price")].iloc[0]
    assert row["venue_iv_available"] == 120 and row["forward_available"] == 0
    assert row["match_fraction"] == 0
    checks = pd.read_csv(partial / "checks.csv")
    btc = checks.query("currency == 'BTC' and window == '14-17' and convention == @PRIMARY").set_index("check")
    assert tuple(btc.loc["synchronous_mark", ["eligible", "covered", "matches", "wednesdays"]]) == (120, 100, 100, 5)
    assert btc.loc["synchronous_trade", "matches"] == 0
    assert btc.loc["crossfit", "match_rate"] == 1
    assert btc.loc["call_put", "covered"] == 30
    assert btc.loc["native_exact", "status"] == "inconclusive"
    assert checks.query("currency == 'ETH'")["status"].eq("inconclusive").all()
    assert len(pd.read_csv(partial / "checks_by_date.csv").query("check == 'crossfit'")) == 20

    coverage["complete"] = True
    meta.write_text(json.dumps(coverage))
    full = run(data, config_path, AMENDMENT, tmp_path / "full")
    manifest = json.loads((full / "manifest.json").read_text())
    assert manifest["decision"] == "supported" and manifest["run_status"] == "complete"
    coverage["trades"]["sha256"] = "0" * 64
    meta.write_text(json.dumps(coverage))
    with pytest.raises(ValueError, match="SHA-256"):
        run(data, config_path, AMENDMENT, tmp_path / "bad", allow_partial=True)
    assert not (tmp_path / "bad").exists()
    assert not list(tmp_path.glob(".forward-audit-*"))
    shutil.rmtree(data)
    empty = run(data, config_path, AMENDMENT, tmp_path / "empty", allow_partial=True)
    assert json.loads((empty / "manifest.json").read_text())["decision"] == "inconclusive"


def test_historical_audit_reviews_documented_gaps_without_claiming_full_coverage(tmp_path):
    from src.historical_design import AVAILABILITY_FILE, HISTORICAL_LABEL, WINDOW_FIELDS, expected_windows
    from src.run_analysis import ROOT, sha256, verify_forward_audit

    config = yaml.safe_load(CONFIG.read_text())
    sample = config["sample"]
    sample.update(start_date="2024-12-25", end_date="2025-01-29")
    config["historical"] = {"design": HISTORICAL_LABEL}
    config_path = tmp_path / "historical.yaml"
    config_path.write_text(yaml.safe_dump(config))
    data = tmp_path / "cache"
    data.mkdir()
    loaded = list(synthetic_archive())
    trades = data / "deribit_trades.parquet"
    pq.write_table(pa.Table.from_pylist(loaded, schema=trade_schema()), trades)
    counts = pd.DataFrame(loaded).assign(date=lambda rows: rows["date"].astype(str)).groupby(list(WINDOW_FIELDS)).size()
    missing = ("2024-12-25", "BTC", "option", "14-17")
    sequence_gap = ("2025-01-08", "BTC", "option", "14-17")
    windows = [dict(zip(WINDOW_FIELDS, key), archived=key != missing, rows=int(counts.get(key, 0)))
               for key in sorted(expected_windows(sample))]
    next(row for row in windows if tuple(row[key] for key in WINDOW_FIELDS) == sequence_gap).update(
        source="tardis_public_replay", missing_seq_in_observed_ranges=2,
    )
    metadata = data / "deribit_coverage.json"
    metadata.write_text(json.dumps({"complete": False, "trades": {"sha256": sha256(trades), "rows": len(loaded), "windows": windows}}))
    fred = data / "fred.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2024-12-30").date()], "series": ["DTB3"], "value": [5.0]}).to_parquet(fred)
    (data / "fred_coverage.json").write_text(json.dumps({"complete": True, "cache_sha256": sha256(fred)}))

    preliminary = run(data, config_path, AMENDMENT, tmp_path / "preliminary", allow_partial=True)
    assert json.loads((preliminary / "manifest.json").read_text())["decision"] == "inconclusive"
    with pytest.raises(ValueError, match="requires matching documented archive coverage"):
        verify_forward_audit(preliminary, data, ROOT, config_path)

    gap = dict(zip(WINDOW_FIELDS, missing), reason="unavailable on historical source", evidence="fixture probe")
    (data / AVAILABILITY_FILE).write_text(json.dumps({
        "schema_version": 1, "config_sha256": sha256(config_path), "deribit_coverage_sha256": sha256(metadata),
        "unavailable_windows": [gap],
    }))
    output = run(data, config_path, AMENDMENT, tmp_path / "documented")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["decision"] == "supported"
    assert manifest["run_status"] == "historical_documented_gaps"
    assert manifest["archive_coverage"]["scheduled_wednesdays"] == 6
    assert manifest["archive_coverage"]["documented_unavailable_windows"] == 1
    assert manifest["archive_coverage"]["unverified_windows"] == 0
    assert manifest["archive_coverage"]["archived_windows_with_sequence_gaps"] == 1
    assert (output / "archive_windows.csv") in verify_forward_audit(output, data, ROOT, config_path)
    row = pd.read_csv(output / "archive_windows.csv").set_index(list(WINDOW_FIELDS)).loc[sequence_gap]
    assert (row["status"], row["source"], row["sequence_gaps"]) == ("archived_with_sequence_gaps", "tardis_public_replay", 2)
    periods = pd.read_csv(output / "historical_fields_by_year.csv").query("currency == 'BTC' and window == '14-17'").set_index("year")
    assert periods.loc[2024, "option_windows_unavailable"] == 1
    assert periods.loc[2024, "trades_with_iv"] == 0
    assert periods.loc[2025, "trades_with_iv"] == 120
    assert periods.loc[2025, "option_windows_with_sequence_gaps"] == 1


def test_sufficient_native_exact_evidence_supersedes_proxy_disagreement():
    sample = yaml.safe_load(CONFIG.read_text())["sample"]
    checks = pd.DataFrame(dict(currency="BTC", window="14-17", convention=PRIMARY,
                               check=["native_exact", "call_put", "crossfit", "synchronous_mark"],
                               status=["pass", "fail", "fail", "fail"]))
    evidence = _decision(checks, sample, "complete")
    assert evidence["decision"] == "supported" and evidence["checks"]["synchronous_mark"] == "fail"
    checks.loc[0, "status"] = "fail"
    assert _decision(checks, sample, "complete")["decision"] == "not_supported"
    checks.loc[0, "status"] = "inconclusive"
    checks.loc[3, "status"] = "inconclusive"
    assert _decision(checks, sample, "complete")["decision"] == "inconclusive"
