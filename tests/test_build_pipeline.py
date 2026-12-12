"""Check failure and invalidation cases in the reproduction and report build."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
from typing import Never

import pytest

from src import build_docs, run_manifest


@pytest.fixture
def project(tmp_path, monkeypatch):
    frozen = tmp_path / "docs/preregistration"
    frozen.mkdir(parents=True)
    config = b"seed: 42\n"
    (tmp_path / "config.yaml").write_bytes(config)
    (frozen / "config.yaml").write_bytes(config)
    (frozen / "config.sha256").write_text(hashlib.sha256(config).hexdigest() + "  config.yaml\n")
    monkeypatch.setattr(run_manifest, "ROOT", tmp_path)
    return tmp_path


def run_command(stage, code="pass"):
    return run_manifest.record_stage("fixture", stage, [sys.executable, "-c", code])


def write_result(name, content):
    return ("from pathlib import Path\n"
            f"path = Path('results/fixture') / {name!r}\n"
            "path.parent.mkdir(parents=True, exist_ok=True)\n"
            f"path.write_text({content!r})")


def test_verifier_preserves_nested_stage_manifest(project):
    run_command("sims", write_result("simulations/run_manifest.json", "{\"simulated\": true}"))
    record = run_manifest.verify("fixture", ["sims"])
    assert "results/fixture/simulations/run_manifest.json" in record["output_sha256"]


def test_upstream_rerun_refuses_to_bless_tampered_output(project):
    run_command("data")
    run_command("audit", write_result("iv.csv", "original"))
    (project / "results/fixture/iv.csv").write_text("changed")
    with pytest.raises(ValueError, match="Outputs for audit changed"):
        run_command("data")
    with pytest.raises(ValueError, match="Outputs for audit changed"):
        run_manifest.verify("fixture")


@pytest.mark.parametrize("status", [0, 3])
def test_upstream_rerun_invalidates_transitive_dependents(project, status):
    for stage in run_manifest.RELEASE_STAGES:
        assert run_command(stage, write_result(f"{stage}.csv", stage)) == 0
    assert run_command("tests", f"raise SystemExit({status})") == status
    manifest = run_manifest.verify("fixture")
    assert manifest["stages"]["timeseries"]["status"] == "success"
    for stage in ("run", "upgrades", "docs", "slides"):
        assert manifest["stages"][stage]["status"] == "invalidated"
        assert f"results/fixture/{stage}.csv" not in manifest["output_sha256"]
    with pytest.raises(ValueError, match=r"slides \(invalidated\)"):
        run_manifest.verify("fixture", ["slides"])


def test_stage_cannot_overwrite_another_stages_output(project):
    run_command("data", write_result("report.csv", "data stage owns it"))
    with pytest.raises(ValueError, match="Outputs for data changed"):
        run_command("audit", write_result("report.csv", "overwritten"))
    with pytest.raises(ValueError, match="Outputs for data changed"):
        run_manifest.verify("fixture")


def test_interrupted_stage_can_retry_after_rewriting_an_owned_output(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = project / "results/fixture/report.csv"
    assert run_command("data", write_result(report.name, "initial")) == 0

    def interrupt(*args: object, **kwargs: object) -> Never:
        """Simulate a Ctrl-C after the child has written a partial output."""
        report.write_text("partial")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(run_manifest.subprocess, "run", interrupt)
        assert run_command("data") == 130

    record = run_manifest.verify("fixture")
    assert record["stages"]["data"]["status"] == "failed"
    assert record["output_sha256"] == {}
    assert run_command("data", write_result(report.name, "complete")) == 0
    assert run_manifest.verify("fixture", ["data"])["stages"]["data"]["status"] == "success"


def test_original_and_active_preregistrations_are_checked_independently(project):
    folder = project / "docs/preregistration"
    amended = b"seed: 42\nreporting:\n  jump_presence: bootstrap_likelihood_ratio\n"
    (project / "config.yaml").write_bytes(amended)
    (folder / "config_pre_btc.yaml").write_bytes(amended)
    (folder / "config_pre_btc.sha256").write_text(hashlib.sha256(amended).hexdigest() + "  config_pre_btc.yaml\n")
    run_manifest.verify_preregistration()
    (project / "config.yaml").write_text("seed: 43\n")
    with pytest.raises(ValueError, match="Active config.yaml differs"):
        run_manifest.verify_preregistration()
    (project / "config.yaml").write_bytes(amended)
    (folder / "config.yaml").write_text("seed: 43\n")
    with pytest.raises(ValueError, match="config.yaml differs from its stored"):
        run_manifest.verify_preregistration()


@pytest.mark.parametrize(("ratio", "p_value", "expected"), [
    ("1.50001", "0.00999", "A"), ("1.5", "0.00999", "B"), ("1.50001", "0.01", "B"),
])
def test_speech_selection_uses_strict_unrounded_values(ratio, p_value, expected):
    config = {"speech": {"variant_a": {"ratio_key": "us.t5.sv.ratio", "p_key": "us.lr.svc.p",
              "ratio_min_exclusive": 1.5, "p_max_exclusive": 0.01}}}
    values = {"us.sv.ratio": "1.50", "us.lr.svc.p": "0.010"}
    raw = {"us.sv.ratio": ratio, "us.lr.svc.p": p_value}
    assert build_docs.speech_variant(values, raw, config) == expected


def test_unselected_branch_can_have_unavailable_values():
    template = """## Слайд 1 · Example (0:15)
**Говорить:** Here is {{us.common}}.
**Вариант A** (rule) — **Говорить:** First {{us.a}}.
**Вариант B** (else) — **Говорить:** Second {{us.b}}.
## Правило выбора ответа
- **Вариант A:** «Answer A.»
- **Вариант B:** «Answer B.»
## Распределение по докладчикам
"""
    result = build_docs.render_speech(template, {"us.common": "a result", "us.b": "branch B"}, "B", "fixture")
    assert "Second branch B." in result
    assert "First" not in result
    assert "{{" not in result
    with pytest.raises(ValueError, match="Missing generated values: us.b"):
        build_docs.render_speech(template, {"us.common": "a result"}, "B", "fixture")


def test_original_iv_audit_does_not_replace_archive_denominator(tmp_path):
    audit = tmp_path / "data_audit"
    audit.mkdir()
    (audit / "iv_conventions.csv").write_text(
        "population,forward,convention,matches,venue_iv_available,total_trades,match_fraction_given_inversion\n"
        "all_inverse,nearest_future,black,80,100,125,1.0\n"
        "all_inverse,daily_basis,black,70,100,125,0.7\n"
        "BTC_primary_design,synchronized,black,10,12,15,1.0\n"
    )
    config = {"sample": {"primary_currency": "BTC", "iv_audit": {"min_matching_fraction_inclusive": 0.95,
              "max_abs_error_percentage_points_exclusive": 0.05}}}
    values = build_docs.archive_iv_values(tmp_path, config)
    assert values["iv.original.rate"] == "80.00%"
    assert values["iv.original.eligible"] == "100"
    assert values["iv.original.all_rate"] == "64.00%"
    assert values["iv.original.all"] == "125"
    assert values["iv.original.method"] == "nearest future"
    assert values["iv.primary.all_fills"] == "66.67% (10/15)"
    assert values["iv.primary.with_iv"] == "83.33% (10/12)"


def test_make_fetch_normalizes_after_downloading(tmp_path):
    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    (tmp_path / "Makefile").write_bytes(makefile.read_bytes())
    (tmp_path / "requirements.txt").touch()
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv/.requirements-stamp").touch()
    (tmp_path / "src").mkdir()
    (tmp_path / "src/data_deribit.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "archive = Path('raw_format_fixture')\n"
        "if sys.argv[-1] == 'all':\n    archive.write_text(' '.join(sys.argv[1:-1]))\n"
        "elif sys.argv[-1] == 'cache':\n"
        "    assert archive.read_text() == ' '.join(sys.argv[1:-1])\n"
        "    Path('deribit_cache_ready').touch()\n"
        "else:\n    raise SystemExit(1)\n"
    )
    for source in ("fred", "dm"):
        (tmp_path / f"src/data_{source}.py").write_text(f"from pathlib import Path\nPath('{source}_cache_ready').touch()\n")
    subprocess.run(["make", "fetch", f"PYTHON={sys.executable}"], cwd=tmp_path, check=True)
    for source in ("deribit", "fred", "dm"):
        assert (tmp_path / f"{source}_cache_ready").is_file()


@pytest.mark.parametrize(("p_value", "recovers", "show_size"), [
    (0.2, False, False), (0.2, True, False), (0.05, True, False), (0.02, False, False), (0.02, True, True),
])
def test_jump_reporting_requires_independent_rejection_and_recovery(tmp_path, p_value, recovers, show_size):
    btc = tmp_path / "btc_jump_inference"
    recovery = tmp_path / "constrained_recovery"
    btc.mkdir()
    recovery.mkdir()
    config_sha = build_docs.sha256(build_docs.ROOT / "config.yaml")
    (btc / "jump_inference.json").write_text(json.dumps({
        "p_value": p_value, "jump_test_rejects": p_value < 0.05, "status": "ok",
        "calibration_source": "observed_btc_panel", "config_sha256": config_sha,
    }))
    (recovery / "identification.json").write_text(json.dumps({
        "constrained_size_recovery_passes": recovers,
        "size_identification_status": "passes" if recovers else "failed",
        "config_sha256": config_sha,
    }))
    config = {"reporting": {"jump_test_alpha": 0.05}}
    values = {"us.svjdc.lam": "0.7", "us.svjdc.delta": "17%"}
    comparisons = [{"id": "R8", "ours": "Raw constrained numbers", "comparison": "pending verification"}]
    build_docs.jump_reporting(tmp_path, config, values, comparisons, {("R8", "svjdc_jump_share"): Decimal("0.3125")})
    assert ("17%" in values["us.jump.size_sentence"]) is show_size
    assert ("17%" in comparisons[0]["ours"]) is show_size
    assert ("us.svjdc.delta" in values) is show_size
    assert ("31.25% of stationary variance" in comparisons[0]["ours"]) is show_size


def test_sv_false_jump_interval_is_reported_below_target(tmp_path):
    simulations = tmp_path / "simulations"
    simulations.mkdir()
    (simulations / "panel_summary.csv").write_text(
        "world,svc_empirical_p_rate,jump_empirical_p_rate,jump_empirical_p_tested,"
        "jump_empirical_p_lo_95,jump_empirical_p_hi_95\n"
        "J,1,1,20,0.83,1\n"
        "SV,0,0.05,20,0.001,0.249\n"
    )
    config = {"reporting": {"simulation_size_check": {"sv_repetitions": 100}}}
    values = build_docs.simulation_values(tmp_path, config)
    assert values["us.sims.SV.false_jump"] == "5.0%"
    assert values["us.sims.SV.false_jump_ci"] == "0.1% to 24.9% (n = 20, preliminary)"


def test_recovery_slide_reports_valid_and_planned_counts(tmp_path):
    estimates = tmp_path / "constrained_recovery"
    estimates.mkdir()
    (estimates / "frequency_size.csv").write_text(
        "model,success,jump_share\nfree,True,0.02\nfree,True,0.03\nfree,False,\nconstrained,True,0.5\n"
    )
    config = {"reporting": {"simulation_size_check": {"null_sqrt_vjump_diagnostic": 0.03,
                                                      "max_null_economic_exceedance_fraction": 0.20}}}
    recovery = {
        "size_identification_status": "failed",
        "size": {"sv_vs_svjd": {"events": 1, "n": 3, "requested": 5,
                                "rate": 1 / 3, "ci_low": 0.0084, "ci_high": 0.9057}},
        "sv_economic_exceedance": {"constrained": {"events": 3, "n": 4, "rate": 0.75}},
    }
    values = build_docs.null_simulation_values(tmp_path, config, recovery)
    assert values["us.sims.SV.lr_count"] == "1/3 valid (5 planned)"
    assert values["us.sims.SV.lr_ci"] == "0.84% to 90.57%"
    assert values["us.sims.SV.free_share"] == "2.50%"
    assert values["us.sims.SV.constrained_count"] == "3/4 (75.0%), limit 20%"
    assert "excludes" in values["us.sims.SV.recovery_sentence"]


def test_jump_share_profile_preserves_separate_grid_regions():
    result = build_docs.profile_summary({
        "profile_confidence_level": 0.95,
        "profile_accepted_grid_regions": [
            {"first_accepted": 0, "last_accepted": 0.15},
            {"first_accepted": 0.3, "last_accepted": 0.3},
        ],
    })
    assert result == "The 95% jump-share profile accepts 0.0% to 15.0%, 30.0% on the evaluated grid."


def test_primary_joint_uses_own_support_and_unrounded_p(tmp_path):
    sensitivity = tmp_path / "forward_sensitivity"
    sensitivity.mkdir()
    (sensitivity / "r3_r9.csv").write_text(
        "id,currency,method,support,status,metric,value\n"
        "R7,BTC,primary_index_times_basis,method_specific,ok,svc_lr,12.4\n"
        "R7,BTC,primary_index_times_basis,method_specific,ok,svc_p,0.00999993\n"
        "R7,BTC,primary_index_times_basis,common,ok,svc_p,0.83\n"
        "R8,BTC,primary_index_times_basis,method_specific,constrained_size_recovery_unconfirmed,svjdc_lam,\n"
        "R9,BTC,primary_index_times_basis,method_specific,ok,jumps_lr,14.2\n"
        "R9,BTC,primary_index_times_basis,method_specific,ok,jumps_p,0.0025\n"
    )
    values, raw = {}, {}
    comparisons = [{"id": id_} for id_ in ("R7", "R8", "R9")]
    measures = build_docs.primary_sensitivity_metrics(tmp_path)
    config = {"speech": {"variant_a": {"p_max_exclusive": 0.01}}}
    build_docs.report_primary_joint(measures, values, raw, comparisons, config)
    assert raw["us.lr.svc.p"] == "0.00999993"
    assert values["us.lr.svc.p"] == "0.00999993"
    assert comparisons[0]["ours"].startswith("LR = 12.4")
    assert comparisons[1] == {"id": "R8"}
    assert comparisons[2]["ours"].endswith("p = 0.0025")
