import numpy as np
import pytest
from scipy.stats import ncx2

from src.vol_timeseries import cir_loglik, fit_cir, simulate_cir


def test_log_density_has_correct_jacobian_and_calendar_gaps():
    a, b, s = params = (.4, 2., .45)
    v = np.array([.15, .12, .17])
    dt = np.array([7, 14]) / 365
    c = 2*b / (s*s*(1-np.exp(-b*dt)))
    expected = ncx2.logpdf(2*c*v[1:], 4*a/s**2, 2*c*np.exp(-b*dt)*v[:-1])
    assert cir_loglik(params, v, dt) == pytest.approx((expected+np.log(2*c*v[1:])).sum())


def test_known_parameters_and_irregular_dates():
    params = np.array([.6, 3., .5])
    dt = np.resize([7/365, 7/365, 14/365], 5000)
    path = simulate_cir(params, .2, dt, np.random.default_rng(568))
    result = fit_cir(path, dt)
    assert result.success
    np.testing.assert_allclose([result.alpha,result.beta,result.sigma_v],params,rtol=.2)
    assert all(v > 0 for v in result.se.values())
    assert result.loglik >= cir_loglik(params, path, dt)


def test_constant_path_and_invalid_intervals_reported():
    with pytest.raises(ValueError, match="constant"):
        fit_cir(np.ones(6), 7/365)
    with pytest.raises(ValueError, match="positive"):
        simulate_cir((.2, 2., .3), .1, [0], np.random.default_rng(1))
