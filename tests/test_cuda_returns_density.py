from dataclasses import replace

import numpy as np
import pytest

from src import returns_test
from src.cuda_returns_density import cuda_return_density
from src.returns_power import PAPER_SVJDC


def test_cuda_physical_density_matches_cpu_at_both_quadrature_orders():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device unavailable")
    except cupy.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")
    rng = np.random.default_rng(42)
    v = rng.uniform(.002, .12, 105)
    t = rng.uniform(.015, .023, len(v))
    r = rng.normal(0, .05, len(v))
    stock = returns_test.fourier_density
    cases = (PAPER_SVJDC, replace(PAPER_SVJDC, lam=0.),
             replace(PAPER_SVJDC, beta=.005, rho=-.95, sigma_v=2., cv=-.75))
    with cuda_return_density(min_work=0) as stats:
        for model in cases:
            for nodes in (192, 384):
                expected = stock(r, t, v, model, nodes=nodes)
                actual = returns_test.fourier_density(r, t, v, model, nodes=nodes)
                np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-12)
        assert stats["cuda_calls"] == 6
    assert returns_test.fourier_density is stock
