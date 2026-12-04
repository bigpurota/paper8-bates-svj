from pathlib import Path

import numpy as np
import pytest
import yaml

from src.simulate import _CIR_PARAMS, _cir_state_score, _get_design, _rank_p, _simulate_panel, run
from src.vol_timeseries import cir_loglik, simulate_cir


CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_panel_matches_weekly_fallback_design():
    design = _get_design(yaml.safe_load(CONFIG.read_text()))
    panel, state = _simulate_panel("J", design, np.random.default_rng(1))
    days, per_day = np.unique(panel.day, return_counts=True)
    assert len(days) == 104
    assert np.all(per_day == 400)
    assert np.all(np.diff(days).astype(int) == 7)
    assert np.all(state > 0)
    first, first_state = _simulate_panel("BS", design, np.random.default_rng(1))
    second, _ = _simulate_panel("BS", design, np.random.default_rng(1))
    assert np.ptp(first_state) == 0
    np.testing.assert_array_equal(first.premium_over_forward, second.premium_over_forward)


def test_exact_cir_state_score_and_finite_sample_rank():
    dt = np.arange(2, 8) / 365
    variance = simulate_cir(_CIR_PARAMS, .32, dt, np.random.default_rng(17))
    steps = 1e-5 * np.eye(len(variance))
    fd = [(cir_loglik(_CIR_PARAMS, variance * np.exp(step), dt)
           - cir_loglik(_CIR_PARAMS, variance * np.exp(-step), dt)) / (2e-5) for step in steps]
    np.testing.assert_allclose(_cir_state_score(_CIR_PARAMS, variance, dt), fd, atol=2e-8)
    assert _rank_p(20, np.arange(20)) == pytest.approx(1 / 21)
    assert _rank_p(19, np.arange(20)) == pytest.approx(2 / 21)


def test_cli_writes_all_simulation_tables(tmp_path):
    config = yaml.safe_load(CONFIG.read_text())
    config["sample"]["end_date"] = "2025-01-08"
    config["simulation"].update(panel_repetitions=1, time_series_repetitions=1, panel_calibration_repetitions=1)
    copy = tmp_path / "smoke.yaml"
    copy.write_text(yaml.safe_dump(config))
    summary = run(copy, tmp_path)
    assert [row["world"] for row in summary] == ["J", "SV", "BS"]
    assert all(row["repetitions"] == 1 for row in summary)
    for output in ("panel_repetitions.csv", "panel_summary.csv", "panel_checks.csv", "cir_repetitions.csv",
                   "cir_summary.csv", "run_manifest.json"):
        assert (tmp_path / output).stat().st_size > 0
