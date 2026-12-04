import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from src import analysis_panel, pricing_checks, run_analysis
from src import btc_jump_inference as inference
from src import btc_jump_profile_shards as shards
from src import btc_jump_profile_null as null_release
from src import btc_jump_profile_progress as profile_progress
from test_btc_jump_inference import toy  # noqa: F401


def test_early_shard_and_reducer_match_stock(toy, monkeypatch, tmp_path):
    frame, _ = toy
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    config["reporting"]["calibration"]["repetitions"] = 3
    config_file = tmp_path / "toy.yaml"
    config_file.write_text(yaml.safe_dump(config))
    real_analyze = inference.analyze_panel
    monkeypatch.setattr(inference, "SHARE_GRID", (0., .25))
    monkeypatch.setattr(inference, "analyze_panel", partial(real_analyze, share_grid=(0., .25)))
    monkeypatch.setattr(run_analysis, "verify_archive", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_preregistration", lambda *args: {config_file})
    monkeypatch.setattr(run_analysis, "verify_forward_audit", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_simulations", lambda *args: (set(), None))
    monkeypatch.setattr(pricing_checks, "table1_checks", lambda: [{"within_tolerance": True}] * 25)
    monkeypatch.setattr(analysis_panel, "load_analysis_panel", lambda *args: SimpleNamespace(panel=frame))
    run = partial(inference.run_market, config_file, tmp_path)

    stock, frozen, early = (tmp_path / name for name in ("stock", "frozen", "early"))
    run(stock)
    plan = shards._freeze(frozen, None, run, full=False, early_null=early)
    bundle = shards._check_bundle(frozen, None)
    early_bundle = shards._check_bundle(early, None)
    assert shards._point_key(plan, plan["points"][0]) == shards._point_key(early_bundle[1], early_bundle[1]["points"][0])
    assert len(list(early.iterdir())) == 4
    null, positive, export, reduced = (tmp_path / name for name in ("null", "positive", "export", "reduced"))
    legacy = stock / ".checkpoints" / plan["stock_key"]
    shards._compute(early_bundle, null, [0.], legacy=legacy)
    assert shards.read_checked(null / "0.json")["origin"] == "legacy_stock"
    shards._export(bundle, export, [.25])
    timings = tmp_path / "timings"
    subprocess.run([sys.executable, "-m", "src.btc_jump_profile_worker", "worker", "--bundle", str(export),
                    "--q", ".25", "--out-dir", str(positive), "--jobs", "2", "--timings", str(timings)],
                   check=True, cwd=Path(__file__).parents[1])
    timed = [shards.read_checked(path) for path in sorted(timings.glob("*.json"))]
    assert [row["repetition"] for row in timed] == [1, 2, 3]
    assert all(row["q"] == .25 and row["seconds"] > 0 for row in timed)
    with pytest.raises(ValueError, match=r"q=0.25: missing"):
        shards._reduce(bundle, [null], run, out=reduced)
    assert not reduced.exists()
    point = positive / "0.25.csv"
    original = point.read_bytes()
    point.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        shards._reduce(bundle, [null, positive], run, out=reduced)
    assert not reduced.exists()
    point.write_bytes(original)

    def no_refit(*args):
        pytest.fail("reducer attempted to refit or simulate")

    monkeypatch.setattr(inference, "_fit_at_zero", no_refit)
    monkeypatch.setattr(inference, "_fit_jump", no_refit)
    monkeypatch.setattr(inference, "_bootstrap", no_refit)
    shards._reduce(bundle, [null, positive], run, out=reduced)
    manifest = json.loads((stock / "manifest.json").read_bytes())
    for name in manifest["outputs"]:
        if name == "jump_inference.json":
            keys = {"elapsed_seconds", "bootstrap_seconds_total", "null_bootstrap_seconds", "null_checkpoint_reused"}
            left, right = (json.loads((directory / name).read_bytes()) for directory in (stock, reduced))
            assert {k: v for k, v in left.items() if k not in keys} == {k: v for k, v in right.items() if k not in keys}
        else:
            keys = ["bootstrap_seconds", "checkpoint_reused"] if name == "share_profile.csv" else []
            left, right = (pd.read_csv(directory / name).drop(columns=keys)
                           for directory in (stock, reduced))
            pd.testing.assert_frame_equal(left, right, check_exact=True)

    snapshot, calibrated = tmp_path / "snapshot", tmp_path / "calibrated"
    null_release.snapshot(early_bundle, null, snapshot)
    assert shards.read_checked(snapshot / "null_snapshot.json")["status"] == "draw_checkpoint_only"
    assert (snapshot / "null_draws.csv").read_bytes() == (null / "0.csv").read_bytes()
    assert set(p.suffix for p in snapshot.iterdir()) == {".csv", ".json"}
    null_release.reduce_null(bundle, null, partial(run, null_only=True), calibrated)
    summary = json.loads((calibrated / "jump_inference.json").read_bytes())
    reference = json.loads((stock / "jump_inference.json").read_bytes())
    for key in ("lr", "p_value", "critical_lr", "bootstrap_completed", "jump_test_rejects"):
        assert summary[key] == reference[key]
    assert shards.read_checked(calibrated / "null_calibration_identity.json")["pending_positive_q"] == [.25]
    initial = profile_progress._initial_lr(tmp_path, early_bundle, "", plan, [])
    start_path = tmp_path / "initial.json"
    shards.write_checked(start_path, initial)
    bounded = tmp_path / "bounded"
    null_release.bound(bundle, null, start_path, bounded)
    assert summary["p_value"] <= shards.read_checked(bounded / "null_p_upper_bound.json")["p_upper_bound"]


def test_v1_cpu_portability_ignores_only_unselected_crypto_instructions(monkeypatch):
    from src import btc_jump_profile_worker as worker

    monkeypatch.setattr(worker, "__cpu_dispatch__", ["AVX2"])
    monkeypatch.setattr(worker, "__cpu_baseline__", ["SSE"])
    frozen = dict(cuda=None, simd=["AVX2", "SSE"], threading={"OPENBLAS_CORETYPE": "Haswell"})
    actual = frozen | {"simd": ["AVX2", "SSE", "VAES", "VPCLMULQDQ"]}
    assert worker._portable_runtime(actual, frozen) == (frozen, ["VAES", "VPCLMULQDQ"])
    with pytest.raises(ValueError, match="numerical runtime"):
        worker._portable_runtime(actual | {"simd": ["SSE", "VAES"]}, frozen)
    with pytest.raises(ValueError, match="numerical runtime"):
        worker._portable_runtime(actual | {"simd": ["AVX2", "SSE", "FMA3"]}, frozen)
    monkeypatch.setattr(worker, "__cpu_dispatch__", ["AVX2", "VAES"])
    with pytest.raises(ValueError, match="numerical runtime"):
        worker._portable_runtime(actual, frozen)


def test_parallel_observed_prepare_has_same_point_keys(toy, monkeypatch, tmp_path):
    from src.btc_jump_profile_prepare import main

    frame, _ = toy
    grid = (0., .15, .25)
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    config_file = tmp_path / "toy.yaml"
    config_file.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(inference, "SHARE_GRID", grid)
    monkeypatch.setattr(inference, "analyze_panel", partial(inference.analyze_panel, share_grid=grid))
    monkeypatch.setattr(run_analysis, "verify_archive", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_preregistration", lambda *args: {config_file})
    monkeypatch.setattr(run_analysis, "verify_forward_audit", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_simulations", lambda *args: (set(), None))
    monkeypatch.setattr(pricing_checks, "table1_checks", lambda: [{"within_tolerance": True}] * 25)
    monkeypatch.setattr(analysis_panel, "load_analysis_panel", lambda *args: SimpleNamespace(panel=frame))
    run = partial(inference.run_market, config_file, tmp_path)
    serial, early, parallel = (tmp_path / name for name in ("serial", "q0", "full-plan-parallel"))
    expected = shards._freeze(serial, None, run, early_null=early)
    main(["--observed-jobs", "2", "--reuse-null", str(early), "--bundle", str(parallel), "--cpu",
          "--config", str(config_file), "--analysis-dir", str(tmp_path)])
    actual = shards.read_checked(parallel / "plan.json")
    assert actual["observed"] == expected["observed"]
    assert actual["points"] == expected["points"]
    assert [shards._point_key(actual, point) for point in actual["points"]] == [
        shards._point_key(expected, point) for point in expected["points"]]

    (tmp_path / "prepare-parallel.log").write_text("Observed q=0.15: converged in 1.0 s\n")
    progress = tmp_path / "progress"
    profile_progress.record(tmp_path, progress)
    pending = pd.read_csv(progress / "positive_q_plan.csv")
    assert pending["q"].tolist() == [.15, .25]
    assert pending["frozen_generator_available"].all()
    assert not pending["bootstrap_timing_available"].any()
    assert shards.read_checked(progress / "initial_observed_lr.json")["source"] == "full_frozen_observed_plan"

    from src.btc_jump_profile_points import prepare_points

    points = tmp_path / "early-positive"
    early_bundle = shards._check_bundle(early, None)
    results = prepare_points(early_bundle, progress / "initial_observed_lr.json", points, [.15, .25], 2)
    assert all(result["fit_success"] for result in results)
    for result, expected_point in zip(results, expected["points"][1:]):
        packet = shards.read_checked(points / f"{result['share']:g}" / "plan.json")
        assert result["point_sha256"] == shards._point_key(expected, expected_point)
        assert result["point_sha256"] == shards._point_key(packet, packet["points"][0])
