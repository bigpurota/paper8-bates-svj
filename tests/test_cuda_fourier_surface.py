from dataclasses import replace

import numpy as np
import pytest

from src.cuda_fourier_surface import cuda_surface
from src.estimate import _FourierGroup, _PreparedPanel, _fit_prepared
from src.simulate import _Design, _simulate_panel, _WORLDS


def test_fused_cuda_affine_surface_matches_cpu_full_fit():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device unavailable")
    except cupy.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")
    days = np.datetime64("2025-01-01") + 7 * np.arange(6)
    design = _Design(tuple(days.astype(str)), 365, (-.6, -.2, .2, .6), .0001)
    panel, variance = _simulate_panel("J", design, np.random.default_rng(20261204))
    prepared = _PreparedPanel(panel)
    truth = _WORLDS["J"]
    start = replace(truth, alpha=.39, beta=1.25, delta=.33)
    evaluate = _FourierGroup.evaluate
    cpu_price, cpu_dv = prepared.surface(truth, variance)
    cpu = _fit_prepared(prepared, "SVJD", start, False, 120)
    with cuda_surface(min_work=0) as dispatch:
        cuda_price, cuda_dv = prepared.surface(truth, variance)
        gpu = _fit_prepared(prepared, "SVJD", start, False, 120)
        assert dispatch["affine_cuda"] > 0
    assert _FourierGroup.evaluate is evaluate
    np.testing.assert_allclose(cuda_price, cpu_price, atol=3e-13, rtol=0)
    np.testing.assert_allclose(cuda_dv, cpu_dv, atol=3e-11, rtol=0)
    assert cpu.success and gpu.success
    np.testing.assert_allclose(gpu.fitted, cpu.fitted, atol=2e-7, rtol=0)
    assert gpu.loglik == pytest.approx(cpu.loglik, abs=.001)
