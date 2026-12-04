import json

import pytest

from src import build_history_deck
from src.build_history_deck import Evidence, conditional_jump_bound, inference, publish_canonical_speech
from src.fit_progress import write_checked
from src.run_manifest import sha256


def test_published_speech_is_identical(tmp_path):
    speech = tmp_path / "SPEECH_EN.md"
    speech.write_bytes("English script\nσ_v = 1.37\n".encode())
    canonical = tmp_path / "SPEECH.md"
    canonical.write_text("Old script")

    receipt = publish_canonical_speech(speech, canonical)

    assert canonical.read_bytes() == speech.read_bytes()
    assert receipt == {"path": "slides/SPEECH.md", "sha256": sha256(speech)}


def test_pending_tests_keep_the_historical_speech_unclassified(tmp_path):
    values = {}
    status = inference(Evidence(), tmp_path, {}, values, {}, {"size_identification_status": "failed"}, None, 1.0)

    assert status == {"svc": "pending", "btc_jump": "pending", "speech_variant": None}
    assert "pending" in values["us.jump.test_sentence"]
    assert "simulation recovery failed" in values["us.jump.size_sentence"]


def test_conditional_bound_counts_failed_and_larger_draws(tmp_path):
    source = {"src/btc_jump_inference.py": "source"}
    initial = {"panel_sha256": "panel", "stock_key": "run", "q0_point_sha256": "point",
               "observed_initial_lr": 10., "stock_source_sha256": source["src/btc_jump_inference.py"]}
    (tmp_path / "null_draws.csv").write_text(
        "replication,share_fixed,lr\n" + "".join(f"{i},0,1.0\n" for i in range(1, 19))
        + "19,0,10.5\n20,0,\n"
    )
    (tmp_path / "observed_null_fit.csv").write_text("share_fixed,loglik\n0,100\n")
    (tmp_path / "null_variance.csv").write_text("date,variance\n2026-01-07,0.3\n")
    checkpoint = {"sha256": sha256(tmp_path / "null_draws.csv")}
    write_checked(tmp_path / "null_snapshot.json", {
        "panel_sha256": "panel", "stock_key": "run", "point_sha256": "point", "source_sha256": source,
        "checkpoint": checkpoint, "status": "draw_checkpoint_only",
        "outputs": {path.name: sha256(path) for path in tmp_path.glob("*.csv")},
    })
    bound = {"status": "conditional_upper_bound", "checkpoint": checkpoint, "initial": initial,
             "threshold_tolerance": 1e-8, "repetitions": 20, "completed": 19, "failures": 1,
             "minimum_completion_met": True, "exceedances_at_initial_lr": 1, "p_upper_bound": 3 / 21}
    path = tmp_path / "null_p_upper_bound.json"
    write_checked(path, bound)

    assert conditional_jump_bound(Evidence(), tmp_path, 20, 100., 1) == (3, 21)
    write_checked(path, bound | {"p_upper_bound": 1 / 21})
    with pytest.raises(ValueError, match="does not reproduce"):
        conditional_jump_bound(Evidence(), tmp_path, 20, 100., 1)


def test_joint_calibration_selects_variant_independently_of_btc_presence(tmp_path, monkeypatch):
    monkeypatch.setattr(build_history_deck, "ROOT", tmp_path)
    design = tmp_path / "historical.yaml"
    monkeypatch.setattr(build_history_deck, "DESIGN", design)
    design.write_text("test-only frozen design\n")
    audit = tmp_path / "forward_audit/manifest.json"
    audit.parent.mkdir()
    audit.write_text("{}\n")
    inputs = {path.relative_to(tmp_path).as_posix(): sha256(path) for path in (design, audit)}
    manifest = {"input_sha256": inputs, "sample_design": "historical_post_request"}
    sensitivity = tmp_path / "forward_sensitivity"
    sensitivity.mkdir()
    sensitivities = sensitivity / "r3_r9.csv"
    sensitivities.write_text(
        "id,currency,method,support,status,metric,value\n"
        "R7,BTC,primary_index_times_basis,method_specific,ok,svc_p,0.049999\n"
        "R8,BTC,primary_index_times_basis,method_specific,ok,svjdc_lam,13.7\n"
        "R8,BTC,primary_index_times_basis,method_specific,ok,svjdc_delta,0.12\n"
    )
    variants = sensitivity / "variants.csv"
    variants.write_text("currency,method,support,status,variant\nBTC,primary_index_times_basis,method_specific,ok,A\n")
    (sensitivity / "manifest.json").write_text(json.dumps(
        manifest | {"outputs": {path.name: sha256(path) for path in (sensitivities, variants)}}))
    jump = tmp_path / "btc_jump_inference"
    jump.mkdir()
    report = jump / "jump_inference.json"
    report.write_text(json.dumps({
        "status": "ok", "calibration_source": "observed_btc_panel", "config_sha256": sha256(design),
        "p_value": 0.075, "jump_test_rejects": False,
    }))
    (jump / "manifest.json").write_text(json.dumps(
        manifest | {"run_id": tmp_path.name, "outputs": {report.name: sha256(report)}}))
    config = {"speech": {"variant_a": {"ratio_key": "us.sv.ratio", "p_key": "us.lr.svc.p",
                                       "ratio_min_exclusive": 2, "p_max_exclusive": 0.05}},
              "reporting": {"jump_test_alpha": 0.05}}
    values, raw = {"us.sv.ratio": "3.19"}, {"us.sv.ratio": "3.19"}
    recovery = {"size_identification_status": "passes", "constrained_size_recovery_passes": True}

    record = inference(Evidence(), tmp_path, config, values, raw, recovery, None, 100.)

    assert record["speech_variant"] == "A"
    assert values["us.lr.svc.p"] == "p = 0.049999"
    assert "does not reject" in values["us.jump.test_sentence"]
    assert "13.7" not in values["us.jump.size_sentence"]
