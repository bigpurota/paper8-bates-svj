import fcntl
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src import forward_sensitivity
from src.analysis_panel import AnalysisPanel, build_analysis_panel
from src.forward_sensitivity import IV, METHODS, NEAREST, PARITY, PRIMARY, analyze_sensitivity, independent_forward
from src.panel import black76


CONFIG = Path(__file__).resolve().parents[1] / "docs/preregistration/config.yaml"
DAY = pd.Timestamp("2025-01-08", tz="UTC")
EXPIRY = pd.Timestamp("2025-03-28 08:00", tz="UTC")
TIME = pd.Timestamp("2025-01-08 14:10:05", tz="UTC")


def _names(fold, prefix="trade_id", n=4):
    identifiers = [f"trade-{i}" for i in range(100)]
    return [key for key in identifiers if sha256(f"BTC\0{prefix}:{key}".encode()).digest()[0] % 2 == fold][:n]


def _trade(trade_id, side, strike=104, forward=110, iv=60, timestamp=TIME, expiry=EXPIRY, **changes):
    days = (expiry - timestamp).total_seconds() / 86_400
    premium = float(black76(strike / forward, days / 365, iv / 100, 0, side == "C"))
    return dict(currency="BTC", date=timestamp.normalize(), expiry=expiry, timestamp_utc=timestamp,
                trade_id=trade_id, option_type=side, maturity_days=days, price=premium, strike=strike,
                iv=iv, index_price=105.0, kind="option", window="14-17", is_quarterly=True,
                settlement="inverse") | changes


def _forward(rows, method):
    return independent_forward(rows, method=method, year_days=365, min_peers=2)


def test_inverse_parity_requires_independent_matching_strikes_and_ignores_iv():
    evaluation, alike, *_ = _names(0)
    call, put, different_strike, next_minute = _names(1)
    rows = pd.DataFrame([
        _trade(evaluation, "C"), _trade(alike, "P"),
        _trade(call, "C", strike=106), _trade(put, "P", strike=106),
        _trade(different_strike, "P", strike=107, forward=160),
        _trade(next_minute, "C", strike=107, timestamp=TIME + pd.Timedelta(minutes=1), forward=160),
    ]).assign(iv=np.nan)
    quotes = _forward(rows, PARITY)
    assert quotes.iloc[:2].tolist() == pytest.approx([110, 110])
    assert pd.isna(quotes.iloc[-1])
    assert _forward(rows.drop(index=3), PARITY).iloc[:2].isna().all()
    modified = rows.copy()
    modified.loc[0, "price"] *= 3
    assert _forward(modified, PARITY).iloc[0] == pytest.approx(quotes.iloc[0])
    assert _forward(rows.sample(frac=1, random_state=27), PARITY).sort_index().equals(quotes)


def test_crossfit_recovers_peer_median_and_never_uses_own_block():
    block = _names(0, prefix="block_trade_id", n=1)[0]
    peer1, peer2, other_expiry, bad_iv = _names(1)
    another_target = _names(0)[0]
    rows = pd.DataFrame([
        _trade("target", "C", forward=160, block_trade_id=block),
        _trade("block-sibling", "P", forward=180, block_trade_id=block),
        _trade(another_target, "P", forward=170),
        _trade(peer1, "C", forward=110), _trade(peer2, "P", forward=114),
        _trade(other_expiry, "P", forward=280, expiry=pd.Timestamp("2025-06-27 08:00", tz="UTC")),
        _trade(bad_iv, "C", forward=260),
    ])
    rows.loc[[0, 6], "iv"] = np.nan
    quotes = _forward(rows, IV)
    assert quotes.iloc[:3].tolist() == pytest.approx([112, 112, 112])
    assert pd.isna(quotes.iloc[5])
    assert _forward(rows.drop(index=4), IV).iloc[:3].isna().all()
    changed = rows.copy()
    changed.loc[:1, ["price", "iv"]] = (0.65, 34)
    assert _forward(changed, IV).iloc[:3].tolist() == pytest.approx(quotes.iloc[:3].tolist())
    # Two trades from one donor event count once and cannot satisfy min_peers.
    donor_block = _names(1, prefix="block_trade_id", n=1)[0]
    rows.loc[3:4, "block_trade_id"] = donor_block
    assert _forward(rows, IV).iloc[:3].isna().all()


@pytest.mark.parametrize("method", [PARITY, IV])
def test_panel_normalizes_observed_premium_even_when_target_iv_is_missing(method):
    config = yaml.safe_load(CONFIG.read_text())
    config["sample"]["moneyness"]["sigma_atm"] = 0.6
    target = _names(0)[0]
    call, put, *_ = _names(1)
    rows = pd.DataFrame([
        _trade(target, "C", strike=110, price=.091),
        _trade(call, "C", strike=110), _trade(put, "P", strike=110),
        _trade("isolated", "C", timestamp=TIME + pd.Timedelta(minutes=5)),
    ])
    rows.loc[0, "iv"] = np.nan
    fred = pd.DataFrame({"date": ["2025-01-06", "2025-01-07"], "value": [5, 0], "series": "DTB3"})
    result = build_analysis_panel(rows, fred, config, forward_method=lambda frame: _forward(frame, method))
    chosen = result.panel.set_index("trade_id").loc[target]
    assert chosen["forward"] == pytest.approx(110)
    assert chosen["strike_over_forward"] == pytest.approx(1)
    assert chosen["premium_over_forward"] == pytest.approx(.091 * 105 / 110)
    assert pd.isna(chosen["iv_decimal"])
    assert result.audit.set_index("stage").loc["missing_forward", "n_before"] == len(rows)
    assert "isolated" not in result.panel["trade_id"].values


def _report_panels():
    frames = {}
    days = pd.date_range(DAY, periods=6, freq="W-WED").repeat(3)
    for i, method in enumerate(METHODS):
        frame = pd.DataFrame(dict(currency="BTC", trade_id=[str(n) for n in range(len(days))], date=days,
                                  timestamp_utc=days + pd.Timedelta(hours=15), expiry=EXPIRY,
                                  strike_over_forward=1 + .01 * i, maturity=.15, rate=.05, is_call=True,
                                  premium_over_forward=.05, normalized_tick=.0001, moneyness_bin=5, group_id=5))
        removed = [i] if i else []
        audit = pd.DataFrame([dict(stage="missing_forward", n_before=len(frame), n_after=len(frame) - len(removed))])
        frames[method] = AnalysisPanel(frame.drop(index=removed), audit, pd.DataFrame(), .6, None)
    return frames


def _estimate(panel, model, *, compute_se):
    ranking = {"BS": 1, "DV": 2, "DVJD": 3, "SV": 4, "SVJD": 5}
    dates = np.unique(panel.day)
    params = SimpleNamespace(alpha=.2, beta=2, sigma_v=.4, rho=0, lam=1, kbar=.1, delta=.2)
    return SimpleNamespace(days=dates, variance=np.linspace(.1, .2, len(dates)), success=True,
                           loglik=ranking[model], sse=.05, params=params, se={}, at_bounds=())


def _cir(values, dt, *, compute_se, valid_transitions):
    return SimpleNamespace(alpha=.2, beta=3, sigma_v=.2, loglik=1, success=True)


def test_reporting_uses_exact_common_trade_ids_and_joint_lr_for_ab():
    config = yaml.safe_load(CONFIG.read_text())
    joint_calls = []

    def joint(panel, cfg, fitted):
        joint_calls.append((len(panel.day), panel.strike_over_forward[0]))
        return dict(svc_lr=12, svc_p=.005 if panel.strike_over_forward[0] < 1.01 else .01,
                    svjdc_lam=.45, svjdc_delta=.08, svjdc_sqrt_vjump=.055, svjdc_jump_share=.04, jumps_lr=9, jumps_p=.02)

    report = analyze_sensitivity(_report_panels(), config, estimate=_estimate, estimate_cir=_cir, fit_joint=joint)
    assert set(report["common_support.csv"]["trade_id"]) == {str(i) for i in range(18)} - {"1", "2", "3"}
    assert report["coverage.csv"].set_index("method").loc[NEAREST, "n_with_forward"] == 17
    assert sorted(length for length, _ in joint_calls) == [15] * 4 + [17] * 3 + [18]
    decisions = report["variants.csv"].set_index(["method", "support"])
    assert decisions.loc[(PRIMARY, "common"), "variant"] == "A"
    assert decisions.loc[(NEAREST, "common"), "variant"] == "B"
    outcomes = report["r3_r9.csv"].set_index(["method", "support", "id", "metric"])
    assert outcomes.at[(PARITY, "common", "R8", "svjdc_lam"), "value"] == .45
    assert outcomes.at[(IV, "common", "R9", "jumps_lr"), "value"] == 9
    change = report["changes.csv"].set_index(["method", "support", "id", "metric"])
    assert change.at[(PARITY, "common", "A/B", "variant"), "status"] == "changed"


def test_reporting_does_not_infer_variant_b_or_lr_without_joint_model():
    config = yaml.safe_load(CONFIG.read_text())
    report = analyze_sensitivity(_report_panels(), config, estimate=_estimate, estimate_cir=_cir, fit_joint=None)
    metrics = report["r3_r9.csv"]
    joint = metrics.loc[metrics["id"].isin(["R7", "R8", "R9"])]
    assert joint["value"].isna().all()
    assert joint["status"].eq("joint_fit_unavailable").all()
    assert report["variants.csv"]["variant"].isna().all()
    assert report["changes.csv"].loc[lambda table: table["id"].eq("A/B"), "status"].eq("undetermined").all()


def test_jump_size_reporting_requires_recovery_and_rejection_when_preregistered():
    config = yaml.safe_load(CONFIG.read_text())
    config["reporting"] = dict(publish_jump_size_requires=["btc_jump_test_rejects", "constrained_size_recovery_passes"],
                               jump_test_alpha=.05)

    def joint(panel, config, fitted):
        return dict(svc_p=.005, jumps_p=.02, svjdc_lam=.45, svjdc_delta=.08, svjdc_sqrt_vjump=.055, svjdc_jump_share=.04)

    def grouped_jump_test(frame, config):
        return .049 if frame["strike_over_forward"].iloc[0] == 1 else .05

    for recovered, primary_status in [(False, "constrained_size_recovery_unconfirmed"), (True, "ok")]:
        report = analyze_sensitivity(_report_panels(), config, estimate=_estimate, estimate_cir=_cir,
                                     fit_joint=joint, size_recovery_passed=recovered, fit_jump_presence=grouped_jump_test)
        r8 = report["r3_r9.csv"].query("id == 'R8'")
        assert r8.loc[r8["method"].eq(PRIMARY), "status"].eq(primary_status).all()
        if recovered:
            assert r8.loc[r8["method"].eq(PARITY), "status"].eq("jump_test_has_not_rejected").all()
        assert report["variants.csv"]["variant"].eq("A").all()

    no_grouped_test = analyze_sensitivity(_report_panels(), config, estimate=_estimate, estimate_cir=_cir,
                                          fit_joint=joint, size_recovery_passed=True)
    assert no_grouped_test["r3_r9.csv"].query("id == 'R8'")["status"].eq("grouped_jump_test_unavailable").all()


def test_joint_adapter_uses_bootstrap_p_and_never_chi_squared_diagnostic(monkeypatch):
    config = yaml.safe_load(CONFIG.read_text())
    params = SimpleNamespace(lam=.5, delta=.2, alpha=.06, beta=2)
    fitted = SimpleNamespace(success=True, params=params, sqrt_jump_variance=.1)
    calibrated = SimpleNamespace(statistic=11, bootstrap_completed=196, p_value=.025, p_chi2=.001)
    uncalibrated = SimpleNamespace(statistic=9, bootstrap_completed=20, p_value=np.nan, p_chi2=.002)
    result = SimpleNamespace(svc=fitted, sv_unrestricted=fitted, svjdc=fitted, r7=calibrated, r9=uncalibrated)
    module = SimpleNamespace(joint_comparison=lambda *args, **kwargs: result)
    monkeypatch.setattr(forward_sensitivity, "import_module", lambda *args: module)
    statistics = forward_sensitivity.joint_statistics(None, config, {})
    assert statistics["svc_p"] == .025
    assert statistics["svc_bootstrap_completed"] == 196
    assert statistics["jumps_lr"] == 9
    assert "jumps_p" not in statistics
    assert statistics["svjdc_sqrt_vjump"] == .1
    assert statistics["svjdc_jump_share"] == pytest.approx(.25)


def test_grouped_jump_test_reuses_cached_p_only_for_exact_panel(monkeypatch):
    config = yaml.safe_load(CONFIG.read_text())
    config["reporting"] = {"jump_test_alpha": .05}
    frame = _report_panels()[PRIMARY].panel.assign(group_id=0)
    calls = []

    def analyze(target, config, *, profile, jobs):
        calls.append(len(target))
        assert not profile
        return {"p_value": .12, "jump_test_rejects": False}, {}

    module = SimpleNamespace(analyze_panel=analyze, _panel_digest=lambda panel, groups: str(len(groups)))
    monkeypatch.setattr(forward_sensitivity, "import_module", lambda *args: module)
    cached = {"p_value": .05, "jump_test_rejects": False, "panel_sha256": str(len(frame))}
    assert forward_sensitivity.grouped_jump_p(frame, config, cached_summary=cached) == .05
    assert not calls
    assert forward_sensitivity.grouped_jump_p(frame.iloc[1:], config, cached_summary=cached) == .12
    assert calls == [len(frame) - 1]


def test_market_run_blocks_before_building_panels_if_convention_fails(tmp_path, monkeypatch):
    from src import run_analysis

    def reject(*args):
        raise ValueError("convention unavailable")

    def unexpected(*args):
        pytest.fail("Market data was passed to estimation without a positive convention check")

    monkeypatch.setattr(forward_sensitivity, "verify_preregistration", lambda *args: set())
    monkeypatch.setattr(forward_sensitivity, "verify_archive", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_simulations", lambda *args: (set(), None))
    monkeypatch.setattr(run_analysis, "verify_forward_audit", reject)
    monkeypatch.setattr(forward_sensitivity, "build_panels", unexpected)
    out = tmp_path / "not-created"
    with pytest.raises(ValueError, match="convention unavailable"):
        forward_sensitivity.run_market(CONFIG, tmp_path, out)
    assert not out.exists()


def test_market_resumes_published_cases_and_checks_fingerprints(tmp_path, monkeypatch):
    from src import pricing_checks, run_analysis

    module = forward_sensitivity
    amendment = (module.ROOT / module.AMENDMENT).read_bytes()
    root = tmp_path / "project"
    code = root / "src/estimate.py"
    trades = root / "data/cache/deribit_trades.parquet"
    for path, content in ((root / module.AMENDMENT, amendment), (code, b"estimator"), (trades, b"market data")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "verify_preregistration", lambda *args: {CONFIG})
    monkeypatch.setattr(module, "verify_archive", lambda *args: {trades})
    monkeypatch.setattr(run_analysis, "verify_simulations", lambda *args: (set(), None))
    monkeypatch.setattr(run_analysis, "verify_forward_audit", lambda *args: set())
    monkeypatch.setattr(pricing_checks, "table1_checks", lambda: [{"within_tolerance": True}] * 25)
    monkeypatch.setattr(module, "build_panels", lambda *args: _report_panels())

    calls = []
    interrupt = True
    original_evaluate = module._evaluate

    def evaluate(frame, config, **options):
        calls.append(len(frame))
        if interrupt and len(calls) == 2:
            raise KeyboardInterrupt
        replacements = dict(estimate=_estimate, estimate_cir=_cir, fit_joint=None)
        return original_evaluate(frame, config, **(options | replacements))

    monkeypatch.setattr(module, "_evaluate", evaluate)
    out = tmp_path / "resumed"
    with pytest.raises(KeyboardInterrupt):
        module.run_market(CONFIG, tmp_path, out)
    checkpoint = out / ".checkpoints" / f"{PRIMARY}-method_specific.json"
    assert list(checkpoint.parent.glob("*.json")) == [checkpoint]
    assert not (out / "manifest.json").exists()
    record = json.loads(checkpoint.read_text())
    assert record["key"]["input_sha256"][str(trades.relative_to(root))] == module.sha256(trades)
    assert record["key"]["input_sha256"]["src/estimate.py"] == module.sha256(code)

    interrupt = False
    calls.clear()
    module.run_market(CONFIG, tmp_path, out)
    assert len(calls) == 7
    assert len(list(checkpoint.parent.glob("*.json"))) == 8
    fresh = tmp_path / "fresh"
    module.run_market(CONFIG, tmp_path, fresh)
    manifest = json.loads((out / "manifest.json").read_text())
    for name in manifest["outputs"]:
        assert (out / name).read_bytes() == (fresh / name).read_bytes()

    package_a = tmp_path / "package-a"
    package_b = tmp_path / "package-b"
    calls.clear()
    module.run_market(CONFIG, tmp_path, package_a, cases={(method, "method_specific") for method in METHODS})
    module.run_market(CONFIG, tmp_path, package_b, cases={(method, "common") for method in METHODS})
    assert len(calls) == 8
    sources = tuple(package / ".checkpoints" for package in (package_a, package_b))
    assert all(len(list(source.glob("*.json"))) == 4 for source in sources)
    assert all(not (package / "manifest.json").exists() for package in (package_a, package_b))

    calls.clear()
    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match="Missing or invalid forward checkpoint"):
        module.run_market(CONFIG, tmp_path, merged, checkpoint_sources=sources[:1], assemble_only=True)
    assert not calls and not (merged / "manifest.json").exists()
    module.run_market(CONFIG, tmp_path, merged, checkpoint_sources=sources, assemble_only=True)
    assert not calls
    for name in (*manifest["outputs"], "manifest.json"):
        assert (merged / name).read_bytes() == (fresh / name).read_bytes()

    altered_panels = _report_panels()
    altered_panels[PRIMARY].panel.iloc[0, altered_panels[PRIMARY].panel.columns.get_loc("premium_over_forward")] += .002
    with monkeypatch.context() as changed:
        changed.setattr(module, "build_panels", lambda *args: altered_panels)
        with pytest.raises(ValueError, match=f"Missing or invalid forward checkpoint: {PRIMARY}:method_specific"):
            module.run_market(CONFIG, tmp_path, tmp_path / "stale", checkpoint_sources=sources, assemble_only=True)
    assert not calls

    calls.clear()
    record["payload"] += " "
    checkpoint.write_text(json.dumps(record))
    module.run_market(CONFIG, tmp_path, out)
    assert calls == [18]
    for path in (trades, code):
        path.write_bytes(path.read_bytes() + b" changed")
        calls.clear()
        module.run_market(CONFIG, tmp_path, out)
        assert len(calls) == 8

    calls.clear()
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="already running"):
            module.run_market(CONFIG, tmp_path, out)
    assert not calls


def test_recovery_verifies_fit_source_and_results(tmp_path):
    config_hash = forward_sensitivity.sha256(CONFIG)
    summary = {"config_sha256": config_hash, "size_identification_status": "passes",
               "constrained_size_recovery_passes": True}
    (tmp_path / "identification.json").write_text(json.dumps(summary))
    for name in ("replications", "summary", "frequency_size", "speech_values"):
        (tmp_path / f"{name}.csv").write_text("value\n1\n")
    files = {path.name: forward_sensitivity.sha256(path) for path in tmp_path.iterdir()}
    modules = ("constrained_recovery", "estimate", "joint_fit", "pricing", "simulate", "vol_timeseries")
    code = {f"src/{name}.py": forward_sensitivity.sha256(forward_sensitivity.ROOT / "src" / f"{name}.py")
            for name in modules}
    manifest = {"output_sha256": files, "code_sha256": code, "config_sha256": config_hash}
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
    assert forward_sensitivity._verified_recovery(tmp_path, CONFIG)[0]
    code["src/joint_fit.py"] = "old digest"
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="code_sha256"):
        forward_sensitivity._verified_recovery(tmp_path, CONFIG)
