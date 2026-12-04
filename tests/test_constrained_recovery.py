import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import constrained_recovery as recovery
from src.estimate import _PreparedPanel
from src.joint_fit import _JointObjective
from src.simulate import _CIR_PARAMS, _get_design, _simulate_panel, _WORLDS


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
RULES = CONFIG["reporting"]["simulation_size_check"]


def test_exact_intervals_use_actual_n_and_keep_missing_outcomes_visible():
    rate = recovery._proportion([False] * 100, 100)
    assert rate["ci_low"] == 0
    assert rate["ci_high"] == pytest.approx(1 - .025**.01)
    recovered = recovery._proportion([True] * 18 + [False, None], 20)
    assert recovered["n"] == 19 and recovered["events"] == 18
    assert recovered["ci_low_allow_missing"] < recovered["ci_low"]
    assert recovered["ci_high_allow_missing"] > recovered["ci_high"]
    assert recovery._proportion([], 20)["ci_high_allow_missing"] == 1


def test_size_gate_distinguishes_failed_underpowered_and_supported():
    convergence = {w: {"constrained_success": {"rate": 1.}} for w in ("SV", "J")}
    coverage = dict.fromkeys(recovery.QUANTITIES, recovery._proportion([True] * 20, 20))
    quiet = recovery._proportion([False] * 90 + [True] * 10, 100)
    assert recovery._size_gate(coverage, quiet, convergence, RULES)[0] == "passes"
    coverage["lambda"] = recovery._proportion([True] * 19 + [False], 20)
    assert recovery._size_gate(coverage, quiet, convergence, RULES)[0] == "inconclusive"
    failed = recovery._proportion([True] * 21 + [False] * 79, 100)
    assert recovery._size_gate(coverage, failed, convergence, RULES)[0] == "failed"
    convergence["SV"]["constrained_success"]["rate"] = .94
    assert recovery._size_gate(coverage, failed, convergence, RULES)[0] == "inconclusive"


def test_calibration_keeps_failed_draws_and_requires_sufficient_success():
    reference = [{f"{name}_lr": float(i) for name in recovery.TESTS} for i in range(recovery._CALIBRATION_REPS)]
    first, second = recovery.TESTS
    reference[0][f"{first}_lr"] = np.nan
    for row in reference[:3]:
        row[f"{second}_lr"] = np.nan
    evaluation = [{f"{first}_lr": 100., f"{second}_lr": 100.},
                  {f"{first}_lr": 38., f"{second}_lr": 38.}]
    status = recovery._calibrate(reference, evaluation, .05, .95)
    assert status[first]["usable"] and not status[second]["usable"]
    assert evaluation[0][f"{first}_p"] == .05
    assert evaluation[0][f"{first}_reject"] is True
    assert evaluation[1][f"{first}_p"] == .075
    assert evaluation[1][f"{second}_reject"] is None


def test_weekly_scores_sum_to_the_joint_score():
    config = {"sample": {**CONFIG["sample"], "end_date": "2025-02-05"}}
    design = _get_design(config)
    panel, variance = _simulate_panel("J", design, np.random.default_rng(20261205))
    prepared = _PreparedPanel(panel)
    dt = np.diff(prepared.days).astype(int) / design.year_basis
    objective = _JointObjective(prepared, dt, "SVJDC")
    x = objective.encode(_WORLDS["J"], _CIR_PARAMS, variance)
    _, expected = objective.value_and_score(x)
    scores = recovery._weekly_joint_scores(objective, x)
    np.testing.assert_allclose(scores.sum(axis=0), expected, atol=1e-5, rtol=1e-6)


def test_cli_preserves_archive_status_provenance_and_paired_rows(monkeypatch, tmp_path):
    def evaluate(task):
        row = {"stream": task.stream, "world": task.world, "replication": task.replication, "seed": task.seed,
               "input_sha256": task.expected_input_sha256 or f"{task.seed:064x}",
               **dict.fromkeys(("sv_success", "free_success", "cir_success", "svc_success", "constrained_success"), True),
               **{f"{model}_{key}": value for model in ("free", "constrained")
                  for key, value in (("lambda", .1), ("delta", .5), ("sqrt_vjump", .12), ("jump_share", .1),
                                     ("at_bounds", ""))},
               **{f"{name}_lr": 15. if task.world == "J" else 0. for name in recovery.TESTS},
               **{f"{name}_covered": True for name in recovery.QUANTITIES}}
        return row

    monkeypatch.setattr(recovery, "_fit_task", evaluate)
    recovery.main(["--config", str(ROOT / "config.yaml"), "--out-dir", str(tmp_path)])
    result = json.loads((tmp_path / "identification.json").read_text())
    assert result["size_identification_status"] == "failed"
    assert result["constrained_size_recovery_passes"] is False
    assert result["power"]["svc_vs_svjdc"]["events"] == 20
    assert result["coverage"]["lambda"]["truth"] == .55
    assert result["coverage"]["lambda"]["median"] == .1
    assert result["sv_economic_exceedance"]["free_paired"]["median"] == .1
    assert result["speech_values"]["us.svjdc.economic.constrained_paired.median"] == .1
    assert all(not row["passed"] for row in result["archived_free_diagnostics"])
    assert result["original_free_diagnostic_replay"]["BS"]["diagnostic_status"] == "failed"
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config_sha256"] == recovery._sha256(ROOT / "config.yaml")
    assert manifest["output_sha256"]["identification.json"] == recovery._sha256(tmp_path / "identification.json")
    with (tmp_path / "frequency_size.csv").open(newline="") as source:
        pairs = list(csv.DictReader(source))
    assert len(pairs) == 200 and pairs[0]["regime"] == "rarer_at_least_as_large_as_J"
