from dataclasses import replace

import numpy as np
import pytest

from src.cuda_estimate import _activate, _CudaProjection, cuda_projection
from src.estimate import _FourierGroup, _PreparedPanel, _fit_prepared
from src.simulate import _Design, _simulate_panel, _WORLDS


class _NumpyDevice:
    def __getattr__(self, name):
        return np.asarray if name == "asnumpy" else getattr(np, name)


@pytest.fixture(params=("batched_numpy", "cuda"))
def backend(request):
    if request.param == "cuda":
        cupy = pytest.importorskip("cupy")
        try:
            if cupy.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("CUDA device unavailable")
        except cupy.cuda.runtime.CUDARuntimeError as error:
            pytest.skip(f"CUDA runtime unavailable: {error}")
        return cuda_projection(min_work=0)
    return _activate(_CudaProjection(_NumpyDevice(), min_work=0, cache_bytes=64 * 2**20))


@pytest.mark.parametrize("kind", ("dense", "direct", "interpolated"))
def test_projection_and_adjoint_match_existing_rules(backend, kind):
    rng = np.random.default_rng(42)
    n = 240 if kind == "interpolated" else 24
    states = np.arange(n) % 3
    if kind == "dense":
        strike = np.repeat(np.linspace(.7, 1.4, n // 3), 3)
        time = np.full(n, .25)
    else:
        strike = np.linspace(.7, 1.4, n)
        time = np.linspace(.25, .2501, n)
    group = _FourierGroup(time, strike, states, .36, 200_000)
    u = np.linspace(.01, 50., 70)
    phase = np.exp(-1j * group.log_strike[:, None] * u) if kind == "dense" else None
    node_phase = group.strike_projection.rule(u)[1] if kind == "interpolated" else None
    shape = 2, len(group.state), len(group.maturity), len(u)
    kernel = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    weights = rng.normal(size=n)
    expected = group._project(kernel, u, phase, node_phase)
    transpose = group._adjoint(u, phase, node_phase, weights)
    with backend as dispatch:
        actual = group._project(kernel, u, phase, node_phase)
        adjoint = group._adjoint(u, phase, node_phase, weights)
        assert dispatch["project_cuda"] == dispatch["adjoint_cuda"] == 1
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=2e-13)
    np.testing.assert_allclose(adjoint, transpose, atol=3e-13, rtol=2e-13)


def test_surface_vega_score_and_fit_match_existing_estimator(backend):
    days = np.datetime64("2025-01-01") + 7 * np.arange(6)
    design = _Design(tuple(days.astype(str)), 365, (-.6, -.2, .2, .6), .0001)
    panel, variance = _simulate_panel("J", design, np.random.default_rng(20261204))
    prepared = _PreparedPanel(panel)
    truth = _WORLDS["J"]
    start = replace(truth, alpha=.39, beta=1.25, delta=.33)
    trials = [replace(truth, lam=truth.lam + h * 1e-5) for h in range(-2, 3)]
    weights = np.random.default_rng(82).standard_normal(len(prepared.time))
    expected = prepared.surface(truth, variance)
    expected_score = prepared.weighted_fourier_corrections(trials, variance, weights)
    cpu = _fit_prepared(prepared, "SVJD", start, False, 120)
    with backend:
        actual = prepared.surface(truth, variance)
        actual_score = prepared.weighted_fourier_corrections(trials, variance, weights)
        gpu = _fit_prepared(prepared, "SVJD", start, False, 120)
    np.testing.assert_allclose(actual[0], expected[0], atol=3e-13, rtol=0)
    np.testing.assert_allclose(actual[1], expected[1], atol=3e-11, rtol=0)
    np.testing.assert_allclose(actual_score, expected_score, atol=2e-10, rtol=0)
    assert cpu.success and gpu.success
    np.testing.assert_allclose(cpu.fitted, gpu.fitted, atol=2e-7, rtol=0)
    assert gpu.loglik == pytest.approx(cpu.loglik, abs=.001)
