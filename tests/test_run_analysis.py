import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2
import yaml

from src.analysis_tables import return_comparison
from src.estimate import OptionPanel, fit
from src.fit_progress import read_checked, write_fit_progress
from src.pricing import BatesParams, price
from src.run_analysis import (
    ACTIVE, analyze, main, option_panel, original_iv_summary, sha256, stability_wald,
    verify_forward_audit, verify_preregistration, verify_simulations,
)


ROOT = Path(__file__).resolve().parents[1]


def known_panel():
    weeks = pd.to_datetime([
        "2025-03-05", "2025-03-12", "2025-03-26", "2025-04-02", "2025-04-09", "2025-04-16",
        "2025-07-02", "2025-07-09", "2025-07-16", "2025-07-23", "2025-07-30", "2025-08-06",
    ], utc=True)
    quotes = pd.DataFrame({"date": weeks.repeat(4), "maturity": np.tile([60, 60, 91, 150], len(weeks)) / 365,
                           "is_call": np.tile([True, True, False, False], len(weeks)),
                           "moneyness_bin": np.tile([3, 3, 4, 9], len(weeks)),
                           "strike_over_forward": np.tile([.98, 1.01, .98, 1.15], len(weeks)), "rate": .03,
                           "normalized_tick": np.tile([.0001, .0002, .0001, .0002], len(weeks))})
    variance = np.repeat(np.linspace(.10, .20, len(weeks)), 4)
    quotes["premium_over_forward"] = price(1, quotes["strike_over_forward"].to_numpy(),
                                          quotes["maturity"].to_numpy(), .03, variance, BatesParams(),
                                          is_call=quotes["is_call"].to_numpy())
    return SimpleNamespace(panel=quotes, audit=pd.DataFrame([{"n_after": len(quotes)}]),
                           coverage=pd.DataFrame({"date": weeks}), sigma_atm=.4, calibration_n=len(quotes) // 2)


def artificial_fit(panel, model, *, start=None, compute_se=True):
    days = np.unique(panel.day)
    active = ACTIVE[model]
    rank = list(ACTIVE).index(model)
    residuals = np.tile([.0001, -.0004, .0003, 0.], len(days)) / (1 + (4 - rank) / 5)
    return SimpleNamespace(
        model=model, params=BatesParams(.3 if start is None else .33, 1., .36, -.1, .8, -.03, .15),
        days=days, variance=np.linspace(.10, .20, len(days)), residuals=residuals,
        se=dict.fromkeys(active, .01), covariance=np.eye(len(active)) * .01**2,
        sse=residuals @ residuals, loglik=20 + rank, success=True, message="known fit", at_bounds=(),
    )


def test_known_panel_through_wp4_tables_and_bates_figure(tmp_path):
    panel = known_panel()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    config["sample"].update(start_date="2025-01-01", end_date="2025-12-31")
    config["estimation"]["bootstrap"]["repetitions"] = 2
    reference = yaml.safe_load((ROOT / "src/paper_numbers.yaml").read_text())
    dates = np.array(["2025-03-05", "2025-03-12", "2025-03-19", "2025-03-26", "2025-04-02",
                      "2025-04-09", "2025-04-23", "2025-04-30", "2025-05-07"], dtype="datetime64[D]")
    calls = []
    preview = tmp_path / "point_fit_preliminary.json"

    def resample(data, **options):
        assert options == {"repetitions": 2, "block_length_weeks": 4, "seed": config["seed"]}
        summary = read_checked(preview)
        assert summary["status"] == "preliminary_unbootstrapped"
        assert summary["n_wednesdays"] == 12
        assert summary["n_trades"] == 48
        assert [row["model"] for row in summary["fits"]] == config["estimation"]["models"]
        assert all(set(row) <= {"model", "success", "sse", "loglik", "sigma_v"} for row in summary["fits"])
        sample = data.take(np.arange(4 * len(dates)), day=np.repeat(dates, 4))
        yield sample
        yield sample

    def fit_cir(values, dt, *, compute_se, valid_transitions):
        calls.append((dt, valid_transitions))
        return SimpleNamespace(alpha=.2, beta=2., sigma_v=.18 if len(calls) < 5 else .20,
                               loglik=42., se=dict.fromkeys(("alpha", "beta", "sigma_v"), .02), success=True)

    analyze(panel, config, reference, tmp_path, factory=OptionPanel, fit=artificial_fit,
            fit_cir=fit_cir, resample=resample, digitized=ROOT / "data/paper_digitized/figure3.csv",
            table1_maxdiff=.0004956798, fit_progress=partial(write_fit_progress, preview, {"run_id": "fixture"}))
    np.testing.assert_array_equal(calls[0][0][:2], np.array([7, 14]) / 365)
    assert calls[0][1] is None
    assert calls[2][1].tolist() == [True, True, True, False, True, False, False, True]

    table2 = pd.read_csv(tmp_path / "table2.csv").set_index("model")
    assert table2.loc["SV", "half_life_months"] == pytest.approx(12 * np.log(2))
    assert table2.loc["SVJD", "bootstrap_successful"] == 2
    assert np.isnan(table2.loc["BS", "sigma_v"])
    assert table2.loc["SV", "likelihood"] == "iid_gaussian_pseudo_loglikelihood"

    cells = pd.read_csv(tmp_path / "table3.csv")
    assert len(cells) == 40
    short_calls = cells.query("option_type == 'call' and maturity_group == 'short' and moneyness_bin == 3").iloc[0]
    assert short_calls.n_trades == 24
    assert short_calls.mean_ticks == pytest.approx(-.5)
    assert short_calls.sd_ticks == pytest.approx(np.std([1, -2] * 12, ddof=1))
    assert short_calls.within_wednesday_sd_ticks == pytest.approx(np.sqrt(4.5))
    assert cells.query("option_type == 'put' and moneyness_bin == 4").iloc[0].n_trades == 12

    halves = pd.read_csv(tmp_path / "table4.csv")
    assert set(halves["period"]) == {"full_sample", "2025-H1", "2025-H2"}
    assert halves.query("period != 'full_sample'").n_wednesdays.tolist() == [6] * 4
    table5 = pd.read_csv(tmp_path / "table5.csv")
    sigma = table5.query("model == 'SV' and parameter == 'sigma_v'").iloc[0]
    assert sigma.difference == pytest.approx(.18)
    assert sigma.p_wald_diagnostic == pytest.approx(chi2.sf((.18 / (.02 / np.sqrt(2)))**2, 1))
    assert sigma.bootstrap_successful == 2

    comparison = pd.read_csv(tmp_path / "paper_vs_us.csv").set_index("id")
    assert comparison.index.tolist() == ["R1", *(f"R{i}" for i in range(3, 15))]
    assert list(comparison) == ["metric", "paper", "ours", "comparison"]
    assert "25/25" in comparison.loc["R1", "ours"]
    assert comparison.loc["R7", "ours"] == "Недоступно"
    assert "| R14 |" in (tmp_path / "paper_vs_us.md").read_text()
    speech = pd.read_csv(tmp_path / "speech_values.csv").set_index("key")
    assert float(speech.loc["us.sv.ratio", "raw"]) == pytest.approx(2)
    assert speech.loc["us.t5.sv.ratio", "raw"] == speech.loc["us.sv.ratio", "raw"]
    assert "us.lr.svc.p" not in speech.index

    plot = pd.read_csv(tmp_path / "figure3.csv")
    assert len(plot["source"].unique()) == 2
    ours = plot.loc[plot["source"].eq("our option panel")]
    np.testing.assert_allclose(ours[["empirical_mass", "options_mass", "series_mass"]].sum(), 1)
    assert np.isinf(ours.iloc[-1].upper_ratio)
    assert (tmp_path / "figure3_comparison.pdf").read_bytes().startswith(b"%PDF")


def test_option_panel_contract_with_actual_wp2_bs():
    known = known_panel()
    prepared = option_panel(known.panel, OptionPanel)
    result = fit(prepared, "BS")
    assert result.success
    np.testing.assert_allclose(result.variance, np.linspace(.10, .20, 12), atol=1e-10)
    np.testing.assert_allclose(result.residuals, 0, atol=2e-9)


def test_wald_uses_each_fit_covariance_order_and_keeps_boundary_out_of_inference():
    p = BatesParams(alpha=.3, beta=1., sigma_v=.2, rho=.1)
    q = BatesParams(alpha=.4, beta=1., sigma_v=.2, rho=.1)
    a = SimpleNamespace(success=True, at_bounds=(), params=p, se=dict.fromkeys(("rho", "alpha", "beta", "sigma_v")),
                        covariance=np.diag([1., .01, 1., 1.]))
    b = SimpleNamespace(success=True, at_bounds=(), params=q, se=dict.fromkeys(ACTIVE["SV"]),
                        covariance=np.diag([.01, 1., 1., 1.]))
    row = stability_wald("SV", [a, b], 2)
    assert row["df"] == 4
    assert row["statistic"] == pytest.approx(.5)
    b.at_bounds = ("rho",)
    assert stability_wald("SV", [a, b], 2)["status"] == "estimate_at_bound"


def test_original_iv_fraction_has_no_gate():
    sample = yaml.safe_load((ROOT / "config.yaml").read_text())["sample"]
    table = pd.DataFrame({"population": ["ETH_primary_design", "BTC_primary_design"],
                          "match_fraction": [.98, .94], "matches": [98, 94], "venue_iv_available": [100, 100],
                          "total_trades": [100, 110],
                          "convention": "premium_times_forward", "forward": "median_trade_basis",
                          "match_fraction_given_inversion": [.99, .99]})
    summary = original_iv_summary(table, sample)
    assert summary["match_fraction"] == .94
    assert summary["original_cutoff"] == .95
    assert summary["matches"] == 94
    assert summary["match_fraction_all_trades"] == pytest.approx(94 / 110)


def test_forward_gate_checks_design_input_and_passed_criteria(tmp_path):
    amendment = tmp_path / "docs/preregistration/forward_amendment.yaml"
    amendment.parent.mkdir(parents=True)
    amendment.write_text("version: 1\nprimary_convention: known\n")
    cache = tmp_path / "cache"
    cache.mkdir()
    trades = cache / "deribit_trades.parquet"
    trades.write_bytes(b"fixture")
    config = tmp_path / "config.yaml"
    config.write_text("sample:\n  primary_currency: BTC\n  primary_window: ['14:00', '17:00']\n")
    for name in ("deribit_coverage.json", "fred.parquet", "fred_coverage.json"):
        (cache / name).write_bytes(b"fixture")
    table = pd.DataFrame({"currency": "BTC", "window": "14-17", "convention": "known",
                          "check": ["crossfit", "call_put", "synchronous_mark", "native_exact"],
                          "status": ["pass", "pass", "pass", "inconclusive"]})
    decisions = tmp_path / "checks.csv"
    audit = tmp_path / "data_audit.csv"
    audit.write_text("population,matches\nBTC_primary_design,94\n")
    manifest = tmp_path / "manifest.json"
    inputs = {amendment, config, *cache.iterdir()}
    (tmp_path / "src").mkdir()
    code = [tmp_path / "src" / name for name in ("forward_audit.py", "panel.py")]
    for path in code:
        path.write_text("# synthetic fixture")

    def write_report(*, decision="supported", basis="preregistered_proxies", status="complete"):
        table.to_csv(decisions, index=False)
        manifest.write_text(json.dumps({
            "run_status": status, "decision": decision, "decision_basis": basis,
            "checks": table.set_index("check")["status"].to_dict(),
            "input_sha256": {p.name: sha256(p) for p in inputs},
            "code_sha256": {p.name: sha256(p) for p in code},
            "output_sha256": {p.name: sha256(p) for p in (audit, decisions)},
        }))

    write_report(status="preliminary")
    with pytest.raises(ValueError, match="requires a full-archive run"):
        verify_forward_audit(tmp_path, cache, tmp_path)
    write_report()
    assert verify_forward_audit(tmp_path, cache, tmp_path) == {manifest, decisions, audit, *inputs, *code}
    table.loc[1, "status"] = "fail"
    write_report(decision="not_supported")
    with pytest.raises(ValueError, match="not_supported.*call_put=fail"):
        verify_forward_audit(tmp_path, cache, tmp_path)
    table.loc[3, "status"] = "pass"
    write_report(basis="native_exact")
    assert verify_forward_audit(tmp_path, cache, tmp_path)
    trades.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different deribit_trades.parquet"):
        verify_forward_audit(tmp_path, cache, tmp_path)


def test_cli_rejects_non_preregistered_config_before_creating_results(tmp_path, capsys):
    altered = tmp_path / "config.yaml"
    altered.write_text("seed: 42\n")
    out = tmp_path / "results"
    with pytest.raises(SystemExit) as error:
        main(["--config", str(altered), "--out-dir", str(out)])
    assert error.value.code == 1
    assert "config differs from the frozen preregistration" in capsys.readouterr().err
    assert not out.exists()
    verify_preregistration(ROOT / "config.yaml", ROOT)


def test_simulation_gate_rejects_failed_world_at_matching_config(tmp_path):
    simulations = tmp_path / "simulations"
    simulations.mkdir()
    config_path = ROOT / "config.yaml"
    manifest_path = simulations / "run_manifest.json"
    result = {"config_sha256": sha256(config_path), "panel_checks_passed": False,
              "code_sha256": {f"src/{name}": sha256(ROOT / "src" / name)
                              for name in ("estimate.py", "pricing.py", "simulate.py", "vol_timeseries.py")}}
    manifest_path.write_text(json.dumps(result))
    worlds = ["J", "SV", "BS"]
    pd.DataFrame({"world": worlds, "repetitions": [20] * 3}).to_csv(simulations / "panel_summary.csv", index=False)
    checks = pd.DataFrame({"world": worlds, "check": ["svc", "size", "economic_jump"],
                           "passed": [True, True, False]})
    checks.to_csv(simulations / "panel_checks.csv", index=False)
    config = yaml.safe_load(config_path.read_text())
    with pytest.raises(ValueError, match="WP2 criteria failed: BS/economic_jump"):
        verify_simulations(simulations, config, config_path, ROOT)
    checks.loc[checks.world.isin(["BS", "SV"]), ["check", "passed"]] = ["sqrt_jump_variance", False]
    checks.to_csv(simulations / "panel_checks.csv", index=False)
    verify_simulations(simulations, config, config_path, ROOT)
    result["panel_checks_passed"] = True
    manifest_path.write_text(json.dumps(result))
    checks["passed"] = True
    checks.to_csv(simulations / "panel_checks.csv", index=False)
    paths, summary = verify_simulations(simulations, config, config_path, ROOT)
    assert len(paths) == 3
    assert set(summary.index) == set(worlds)


def test_return_comparison_uses_estimated_btc_rows_only():
    table6 = pd.DataFrame({"series": ["BTC", "BTC", "DM"],
                           "hypothesis": ["no_jumps_free_marks", "no_information", "no_information"],
                           "p_bootstrap": [.125, np.nan, np.nan], "p_reference": [np.nan, .013, .001]})
    moments = pd.DataFrame({"series": ["BTC_futures"] * 2, "sample": ["all", "without_largest_week"],
                            "status": ["descriptive_available_cache"] * 2, "n": [72, 71],
                            "excess_kurtosis": [2., .4], "excluded_date_end": [None, "2025-02-05"],
                            "excluded_log_return": [np.nan, -.09]})
    rows, speech = return_comparison(table6, moments)
    assert set(rows) == {"R12", "R13"}
    assert "0.125" in rows["R12"]["ours"]
    assert "cv1.p" not in speech
    _, speech = return_comparison(table6.assign(predictor_timing="verified"), moments)
    assert speech["cv1.p"][1] == .013
    rows, speech = return_comparison(table6, moments.assign(status="estimated"))
    assert rows["R14"]["ours"] == "2 / 0.4"
    assert speech["n_weeks_ts"][1] == 72
    assert speech["t7.outlier_ret"][1] == -.09


def test_failed_free_jump_share_is_retained_and_allows_primary_fit():
    config_path = ROOT / "config.yaml"
    design = yaml.safe_load(config_path.read_text())
    archive = ROOT / "docs/preregistration/config.yaml"
    assert yaml.safe_load(archive.read_text()) == {k:v for k,v in design.items() if k != "reporting"}
    assert design["reporting"]["simulation_size_check"]["null_free_share_diagnostic_is_blocking"] is False

def test_parallel_week_bootstrap_preserves_draw_order():
    from src.estimate import wednesday_bootstrap_panels
    from src.run_analysis import bootstrap_parameters
    from src.vol_timeseries import fit_cir

    panel = option_panel(known_panel().panel, OptionPanel)
    fitted = {"SV": artificial_fit(panel, "SV")}
    config = {"estimation": {"bootstrap": {"repetitions": 3, "block_length_weeks": 2}}, "seed": 12}
    arguments = (panel, fitted, artificial_fit, wednesday_bootstrap_panels, fit_cir, config, 365, {})
    assert bootstrap_parameters(*arguments, jobs=2) == bootstrap_parameters(*arguments)


def test_bootstrap_resumes_completed_draws_and_recomputes_corruption(tmp_path):
    from src.estimate import wednesday_bootstrap_panels
    from src.run_analysis import bootstrap_parameters
    from src.vol_timeseries import fit_cir

    panel = option_panel(known_panel().panel, OptionPanel)
    fitted = {"SV": artificial_fit(panel, "SV")}
    config = {"estimation": {"bootstrap": {"repetitions": 3, "block_length_weeks": 2}}, "seed": 12}
    counts = []

    def interrupt(panel, model, **kwargs):
        counts.append(len(panel.day))
        if len(counts) == 2:
            raise KeyboardInterrupt
        return artificial_fit(panel, model, **kwargs)

    def counted(panel, model, **kwargs):
        counts.append(len(panel.day))
        return artificial_fit(panel, model, **kwargs)

    def run(fit, key="frozen"):
        return bootstrap_parameters(panel, fitted, fit, wednesday_bootstrap_panels, fit_cir, config, 365, {},
                                    checkpoint=(tmp_path, key))

    with pytest.raises(KeyboardInterrupt):
        run(interrupt)
    complete, = tmp_path.glob("*/draw-*.json")
    assert complete.name == "draw-0000.json"
    counts.clear()
    expected = run(counted)
    assert len(counts) == 2
    complete.write_text('{"result": {}}\n')
    counts.clear()
    assert run(counted) == expected and len(counts) == 1
    counts.clear()
    assert run(counted, "changed input") == expected and len(counts) == 3
