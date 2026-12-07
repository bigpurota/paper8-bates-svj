import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import forward_sensitivity as fs
from src import spec_points
from src.estimate import FitResult, OptionPanel
from src.fit_progress import read_checked
from src.panel import black76
from src.pricing import BatesParams
from src.run_analysis import option_panel


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "docs/preregistration/config_pre_btc.yaml"
EXPIRY = pd.Timestamp("2025-03-28", tz="UTC")
DAYS = pd.date_range("2025-01-08", periods=6, freq="7D", tz="UTC")
ATM_IV = {"BTC": 40.0, "ETH": 70.0}
WINDOWS = {"14-17": "14:{:02d}", "08-11": "08:{:02d}"}
SMILE = {(90, "P"): 6.0, (100, "C"): 0.0, (105, "C"): -1.0, (110, "C"): -2.0}


def _trades():
    rows = []
    for currency, base in ATM_IV.items():
        # The robustness window carries a different level; it must not move the ATM scale.
        for window, clock in WINDOWS.items():
            level = base + (15 if window == "08-11" else 0)
            for d, day in enumerate(DAYS):
                stamp = day + pd.Timedelta(clock.format(10 + d) + ":00")
                common = dict(currency=currency, window=window, date=day, expiry=EXPIRY, is_quarterly=True,
                              settlement="inverse", index_price=100.0, combo_id=None)
                rows.append(common | dict(kind="future", trade_id=f"{currency}-{window}-F{d}", timestamp_utc=stamp,
                                          price=100.0, strike=None, option_type=None, iv=None))
                years = (EXPIRY + pd.Timedelta(hours=8) - stamp).total_seconds() / 86_400 / 365
                for (strike, side), skew in SMILE.items():
                    iv = level * (1 + .08 * np.sin(d)) + skew
                    price = float(black76(strike / 100, years, iv / 100, 0, side == "C"))
                    rows.append(common | dict(kind="option", trade_id=f"{currency}-{window}-{d}-{strike}{side}",
                                              timestamp_utc=stamp, strike=float(strike), option_type=side,
                                              price=price, iv=iv))
    return pd.DataFrame(rows)


def _cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _trades().to_parquet(cache / "deribit_trades.parquet")
    days = pd.bdate_range("2024-11-01", "2025-03-31", tz="UTC")
    pd.DataFrame(dict(series="DTB3", date=days, value=0.0)).to_parquet(cache / "fred.parquet")
    for name in ("deribit_coverage.json", "fred_coverage.json"):
        (cache / name).write_text("{}\n")
    return cache


def _analysis(tmp_path, cache, config_path, *, btc_sigma, btc_n, control=(24, 6)):
    directory = tmp_path / "control-run"
    (directory / "forward_audit").mkdir(parents=True)
    audit = directory / "forward_audit" / "manifest.json"
    audit.write_text("{}\n")
    convention = yaml.safe_load((ROOT / fs.AMENDMENT).read_text())["primary_convention"]
    pd.DataFrame([dict(currency=currency, window=window, check="native_exact", convention=convention,
                       status="pass", matches=9, total=10) for currency in ATM_IV for window in WINDOWS]
                 ).to_csv(directory / "forward_audit" / "checks.csv", index=False)
    pd.DataFrame([dict(currency="BTC", sigma_atm=btc_sigma, n_calibration_trades=btc_n)]).to_csv(
        directory / "panel_calibration.csv", index=False)
    pd.DataFrame([dict(model="SV", n_trades=control[0], n_wednesdays=control[1])]).to_csv(
        directory / "table2.csv", index=False)
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    recorded = {"config.yaml": digest(config_path), f"results/{directory.name}/forward_audit/manifest.json": digest(audit)}
    recorded |= {f"data/cache/{path.name}": digest(path) for path in cache.iterdir()}
    (directory / "analysis_manifest.json").write_text(json.dumps({"input_sha256": recorded}))
    return directory


def _btc_scale():
    """Unweighted mean of the primary-window ATM IVs."""
    return float(np.mean([ATM_IV["BTC"] * (1 + .08 * np.sin(d)) for d in range(len(DAYS))]) / 100)


@pytest.fixture
def market(tmp_path, monkeypatch):
    for name in ("verify_preregistration", "verify_archive", "verify_forward_audit"):
        monkeypatch.setattr(spec_points, name, lambda *args, **kwargs: set())
    config_path = tmp_path / "config.yaml"
    config_path.write_bytes(CONFIG.read_bytes())
    cache = _cache(tmp_path)
    analysis = _analysis(tmp_path, cache, config_path, btc_sigma=_btc_scale(), btc_n=len(DAYS))
    return config_path, cache, analysis


def _fake_fit(calls):
    def fit(panel, model, *, compute_se):
        calls.append(model)
        assert compute_se is False
        days = np.unique(panel.day)
        rank = ["BS", "DV", "DVJD", "SV", "SVJD"].index(model)
        params = BatesParams(.2, 2., .5 + .1 * rank, -.1, .5, -.02, .1)
        return FitResult(model, params, days, np.linspace(.1, .2, len(days)) ** (1 + rank / 10), None, None,
                         {"alpha": np.nan}, None, .01, 100. + rank, True, "fake", 3, ())
    return fit


def test_fit_record_round_trip_is_exact():
    days = np.array(["2025-01-08", "2025-01-15"], dtype="datetime64[D]")
    result = FitResult("SV", BatesParams(.1 / 3, 1.7, .41, -.2), days, np.array([.1 / 7, .2 / 3]), np.ones(2), np.ones(2),
                       {"alpha": np.nan, "beta": .3}, None, 1 / 3, 12345.678901234567, True, "ok", 9, ("variance",))
    restored = spec_points.decode_fit(json.loads(json.dumps(spec_points.encode_fit(result), allow_nan=False)))
    assert restored.params == result.params
    assert restored.days.dtype == result.days.dtype and np.array_equal(restored.days, result.days)
    assert np.array_equal(restored.variance, result.variance)
    assert np.isnan(restored.se["alpha"]) and restored.se["beta"] == .3
    assert (restored.sse, restored.loglik, restored.success, restored.at_bounds) == (
        result.sse, result.loglik, True, ("variance",))


def test_specs_select_window_and_currency_with_own_primary_atm_scale(market):
    config_path, cache, _ = market
    config = yaml.safe_load(config_path.read_text())
    eth_scale = np.mean([ATM_IV["ETH"] * (1 + .08 * np.sin(d)) for d in range(len(DAYS))]) / 100
    for spec, (currency, window) in spec_points.SPECS.items():
        frame, summary, audit = spec_points.build_spec(cache, config_path, config, spec)
        label = "08-11" if window == "robustness" else "14-17"
        assert frame["trade_id"].str.startswith(f"{currency}-{label}-").all()
        assert (summary["trades"], summary["wednesdays"]) == (len(DAYS) * len(SMILE), len(DAYS))
        # Every specification uses its currency's primary-window scale and one ATM trade per day.
        assert summary["sigma_atm"] == pytest.approx(_btc_scale() if currency == "BTC" else eth_scale, abs=1e-12)
        assert summary["sigma_atm_calibration_trades"] == len(DAYS)
        assert audit["n_after"].iloc[-1] == len(frame)


def test_published_btc_scale_and_control_size_are_enforced():
    summary = dict(spec="btc_robustness_window", currency="BTC", sigma_atm=.45, sigma_atm_calibration_trades=10,
                   trades=5, wednesdays=2)
    calibration = pd.DataFrame([dict(currency="BTC", sigma_atm=.45, n_calibration_trades=10)]).set_index("currency")
    table2 = pd.DataFrame([dict(model="SV", n_trades=5, n_wednesdays=2)]).set_index("model")
    spec_points._check_reference(summary, calibration, table2)
    spec_points._check_reference(summary | dict(spec="eth_primary_window", currency="ETH", sigma_atm=.7), calibration, table2)
    with pytest.raises(ValueError, match="ATM scale"):
        spec_points._check_reference(summary | dict(sigma_atm=.46), calibration, table2)
    with pytest.raises(ValueError, match="Table 2"):
        spec_points._check_reference(summary | dict(spec=spec_points.CONTROL, trades=6), calibration, table2)
    spec_points._check_reference(summary | dict(spec=spec_points.CONTROL), calibration, table2)


def test_run_writes_tables_manifest_and_resumes_per_fit_and_case(market, tmp_path, monkeypatch):
    config_path, cache, analysis = market
    calls = []
    monkeypatch.setattr(fs, "fit", _fake_fit(calls))
    out = tmp_path / "out"
    specs = (*spec_points.DEFAULT_SPECS, spec_points.CONTROL)
    tables = spec_points.run(config_path, cache, analysis, out, specs=specs)
    assert sorted(calls) == sorted(["BS", "DV", "DVJD", "SV", "SVJD"] * len(specs))
    metrics = pd.read_csv(out / "r3_r6.csv")
    assert set(metrics["spec"]) == set(specs) and set(metrics["id"]) == set(spec_points.METRICS)
    assert metrics["status"].eq("ok").all() and metrics["trades"].eq(24).all() and metrics["wednesdays"].eq(6).all()
    rows = metrics.set_index(["spec", "id", "metric"])["value"]
    for spec in specs:
        assert rows[spec, "R3", "ascending_pseudo_loglikelihood_order"] == "BS < DV < DVJD < SV < SVJD"
        assert float(rows[spec, "R4", "sv_minus_dvjd_pseudo_loglikelihood"]) == pytest.approx(1)
        assert float(rows[spec, "R5", "option_sigma_v"]) == pytest.approx(.8)
    assert len(pd.read_csv(out / "model_fits.csv")) == 5 * len(specs)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert {name: sha256((out / name).read_bytes()).hexdigest() for name in tables} == manifest["output_sha256"]
    assert manifest["panels"]["eth_primary_window"]["native_exact_status"] == "pass"
    assert f"results/{analysis.name}/analysis_manifest.json" not in manifest["input_sha256"]  # outside ROOT
    assert str(analysis / "analysis_manifest.json") in manifest["input_sha256"]
    assert "src/spec_points.py" in manifest["input_sha256"]
    first = (out / "r3_r6.csv").read_bytes()

    calls.clear()
    spec_points.run(config_path, cache, analysis, out, specs=specs)
    assert calls == [] and (out / "r3_r6.csv").read_bytes() == first
    checkpoints = out / ".checkpoints"
    (checkpoints / "eth_primary_window" / "case.json").unlink()
    (checkpoints / "eth_primary_window" / "SVJD.json").unlink()
    (checkpoints / "btc_robustness_window" / "case.json").write_text("{}")  # corrupt: recomputed from stored fits
    spec_points.run(config_path, cache, analysis, out, specs=specs)
    assert calls == ["SVJD"] and (out / "r3_r6.csv").read_bytes() == first
    case = read_checked(checkpoints / "eth_primary_window" / "case.json")
    assert case["key"]["panel_sha256"] == manifest["panels"]["eth_primary_window"]["panel_sha256"]


def test_failed_fit_keeps_finished_units_and_reports(market, tmp_path, monkeypatch):
    config_path, cache, analysis = market
    calls = []
    fake = _fake_fit(calls)

    def flaky(panel, model, *, compute_se):
        if model == "DVJD":
            raise ArithmeticError("diverged")
        return fake(panel, model, compute_se=compute_se)

    monkeypatch.setattr(fs, "fit", flaky)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="eth_primary_window:DVJD"):
        spec_points.run(config_path, cache, analysis, out, specs=("eth_primary_window",))
    assert sorted(path.stem for path in (out / ".checkpoints" / "eth_primary_window").glob("*.json")) == [
        "BS", "DV", "SV", "SVJD"]
    assert not (out / "r3_r6.csv").exists()
    monkeypatch.setattr(fs, "fit", fake)
    calls.clear()
    spec_points.run(config_path, cache, analysis, out, specs=("eth_primary_window",))
    assert calls == ["DVJD"]


def test_panels_only_counts_without_fitting(market, tmp_path, monkeypatch):
    config_path, cache, analysis = market
    monkeypatch.setattr(fs, "fit", lambda *args, **kwargs: pytest.fail("panels-only must not fit"))
    out = tmp_path / "out"
    spec_points.run(config_path, cache, analysis, out, panels_only=True)
    panels = pd.read_csv(out / "panels.csv").set_index("spec")
    assert list(panels.index) == list(spec_points.DEFAULT_SPECS)
    assert panels["trades"].eq(24).all()
    assert json.loads((out / "manifest.json").read_text())["status"] == "panels_only"
    assert not (out / "r3_r6.csv").exists()


def test_inputs_must_match_the_published_analysis(market, tmp_path):
    config_path, cache, analysis = market
    (cache / "fred.parquet").write_bytes((cache / "fred.parquet").read_bytes() + b"\0")
    with pytest.raises(ValueError, match="fred.parquet"):
        spec_points.run(config_path, cache, analysis, tmp_path / "out", panels_only=True)


def test_stored_fits_reproduce_direct_evaluate_with_real_estimator(market):
    """The checkpointed path gives exactly what forward_points' direct call gives."""
    config_path, cache, _ = market
    config = yaml.safe_load(config_path.read_text())
    frame, _, _ = spec_points.build_spec(cache, config_path, config, "eth_primary_window")
    panel = option_panel(frame, OptionPanel)
    fits = {}
    for model in spec_points.fitted_models(frame, config["estimation"]["models"]):
        _, _, record, _ = spec_points.fit_unit(("eth_primary_window", model, panel))
        fits[model] = json.loads(json.dumps(record, allow_nan=False))
    model_rows, metrics = spec_points.evaluate_case(frame, config, fits)
    direct_rows, direct_metrics, _ = fs._evaluate(frame, config, estimate=fs.fit, estimate_cir=fs.fit_cir, fit_joint=None,
                                                  size_recovery_passed=False, fit_jump_presence=None)
    assert model_rows == direct_rows
    assert metrics == [row for row in direct_metrics if row["id"] in spec_points.METRICS]
    values = {(row["id"], row["metric"]): row["value"] for row in metrics}
    order = values["R3", "ascending_pseudo_loglikelihood_order"]
    # DV can collapse to BS on this small synthetic panel, so ties are allowed; all five models must be ranked.
    assert order.count("<") + order.count("=") == 4
    assert values["R5", "option_sigma_v"] is not None


def test_process_pool_units_match_inline_units():
    days = np.repeat(np.array(["2025-01-08", "2025-01-15"], dtype="datetime64[D]"), 3)
    strikes = np.tile([.95, 1., 1.05], 2)
    prices = black76(strikes, .2, np.repeat([.4, .5], 3), 0, True)
    panel = OptionPanel(days, np.full(6, .2), strikes, np.zeros(6), np.ones(6, bool), prices)
    results = {}
    for jobs in (1, 2):
        stored = []
        failures = spec_points._run_units([("a", "BS", panel), ("b", "BS", panel.take([0, 1, 2]))], jobs,
                                          lambda *result: stored.append(result[:3]))
        assert failures == []
        results[jobs] = sorted(json.dumps(item, sort_keys=True) for item in stored)
    assert results[1] == results[2]
