from dataclasses import replace
import json

import numpy as np
import pytest

from src import estimate
from src.cuda_cli import _validated_merton_settings
from src.cuda_merton import merton_cuda, merton_source_hashes
from src.cuda_merton_benchmark import _CASES, _START, load_panel, simulate_premiums


def test_synthetic_benchmark_ignores_market_premiums(tmp_path):
    days = np.datetime64("2025-01-01") + 7 * np.arange(2)
    path = tmp_path / "panel.npz"
    market_premiums = np.array([-.31, 1.26])
    np.savez(path, day=days, maturity=[.12, .23], strike_over_forward=[.65, 1.43],
             rate=[.03, .04], is_call=[False, True], premium_over_forward=market_premiums)
    geometry = load_panel(path)
    market = load_panel(path, market_premiums=True)
    np.testing.assert_array_equal(market.premium_over_forward, market_premiums)
    np.testing.assert_array_equal(simulate_premiums(geometry, 42).premium_over_forward,
                                  simulate_premiums(market, 42).premium_over_forward)


def test_merton_cli_rejects_stale_or_imprecise_evidence():
    report = {"passed": True, "model": "DVJD", "precision": "float64", "device": {"name": "fixture"},
              "source_sha256": merton_source_hashes(), "cuda_min_work": 100_000,
              "case_comparisons": {label: {"max_abs_price": 2e-15, "max_abs_dvar": 4e-14} for label in _CASES},
              "fits": {"cpu": [{"success": True}], "cuda": [{"success": True, "dispatch": {"cuda_calls": 42}}]},
              "fit_differences": [{"max_abs_fitted_price": 2e-9, "abs_loglik": 5e-9}]}
    settings, hardware = _validated_merton_settings(json.dumps(report), 0)
    assert settings == {"device": 0, "min_work": 100_000}
    assert hardware == report["device"]
    report["source_sha256"]["estimate.py"] = "stale"
    with pytest.raises(ValueError, match="passing FP64"):
        _validated_merton_settings(json.dumps(report), 0)
    report["source_sha256"] = merton_source_hashes()
    report["fit_differences"][0]["abs_loglik"] = .002
    with pytest.raises(ValueError, match="passing FP64"):
        _validated_merton_settings(json.dumps(report), 0)


@pytest.fixture
def cuda():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device unavailable")
    except cupy.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")


def test_merton_gpu_matches_price_and_derivative_at_bounds(cuda):
    rng = np.random.default_rng(42)
    strikes = np.r_[np.geomspace(.04, 25., 105), 1.]
    logs = np.log(strikes)
    maturity = rng.uniform(.002, 2., len(strikes))
    cpu = estimate._merton_time_value
    with merton_cuda(min_work=0) as dispatch:
        for params, variance in _CASES.values():
            args = strikes, logs, maturity, np.full_like(strikes, variance), params
            expected = cpu(*args)
            actual = estimate._merton_time_value(*args)
            np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=3e-13)
            np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=3e-11)
        assert dispatch["cuda_calls"] == len(_CASES)
    assert estimate._merton_time_value is cpu


def test_merton_gpu_matches_full_fit(cuda):
    rng = np.random.default_rng(42)
    n = 640
    geometry = estimate.OptionPanel(
        np.datetime64("2025-01-01") + 7 * (np.arange(n) % 8),
        rng.uniform(.04, 1.0, n), rng.uniform(.6, 1.6, n), np.full(n, .03),
        rng.random(n) > .5, np.zeros(n),
    )
    panel = simulate_premiums(geometry, 20261204)
    start = replace(_START, beta=1.15)
    cpu = estimate.fit(panel, "DVJD", start=start, compute_se=False)
    with merton_cuda(min_work=0) as dispatch:
        gpu = estimate.fit(panel, "DVJD", start=start, compute_se=False)
    assert dispatch["cuda_calls"] > 0
    assert cpu.success and gpu.success
    np.testing.assert_allclose(cpu.fitted, gpu.fitted, rtol=0, atol=2e-7)
    assert gpu.loglik == pytest.approx(cpu.loglik, abs=.001)
