"""Independent numerical references and invariants for the Bates pricer."""

from dataclasses import replace
from math import exp, log, pi, sqrt

import numpy as np
import pytest
import QuantLib as ql
from scipy.integrate import quad, solve_ivp
from scipy.stats import norm, poisson

from src.pricing import (
    BatesParams,
    characteristic,
    cumulants,
    expected_average_variance,
    half_life_months,
    jump_variance,
    log_characteristic,
    log_characteristic_affine,
    price,
    restrict_model,
)
from src.pricing_checks import TABLE1_TOLERANCE_CENTS, table1_checks


CASES = (
    (0.0225, BatesParams(0.09, 4, 0.30, 0.10, 0.0, 0.0, 0.0)),
    (0.13, BatesParams(0.18, 1.1, 0.80, -0.65, 1.3, -0.12, 0.24)),
    (0.30, BatesParams(0.30, 3.2, 0.45, 0.55, 2.2, 0.09, 0.33)),
    (0.08, BatesParams(0.20, 0.40, 0.95, 0.54, 0.6, -0.25, 0.10)),
)


def _black_reference(forward, strike, maturity, rate, vol, is_call):
    variance = vol**2 * maturity
    d1 = (np.log(forward / strike) + variance / 2) / sqrt(variance)
    d2 = d1 - sqrt(variance)
    side = 1 if is_call else -1
    return side * exp(-rate * maturity) * (forward * norm.cdf(side * d1) - strike * norm.cdf(side * d2))


def _assert_parity(forward, strikes, maturity, rate, v0, params):
    call = price(forward, strikes, maturity, rate, v0, params, True)
    put = price(forward, strikes, maturity, rate, v0, params, False)
    np.testing.assert_allclose(call - put, np.exp(-rate * maturity) * (forward - strikes), atol=1e-12, rtol=0)


def test_paper_table1_p_fourier():
    rows = table1_checks()
    assert len(rows) == 25
    assert max(row["abs_diff_cents"] for row in rows) <= TABLE1_TOLERANCE_CENTS
    assert all(row["within_tolerance"] for row in rows)


@pytest.mark.parametrize("sigma_v", [0.0, 1e-11])
@pytest.mark.parametrize("is_call", [True, False])
def test_black_76_constant_variance_limit(sigma_v, is_call):
    spot, maturity, rate, carry, vol = 95, 0.6, 0.05, 0.025, 0.41
    forward = spot * exp(carry * maturity)
    strikes = np.linspace(20, 200, 21)
    params = BatesParams(sigma_v=sigma_v, rho=-0.3)
    actual = price(forward, strikes, maturity, rate, vol**2, params, is_call)
    expected = _black_reference(forward, strikes, maturity, rate, vol, is_call)
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
    _assert_parity(forward, strikes, maturity, rate, vol**2, params)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("v0", [0.0, 0.055])
def test_merton_poisson_series_limit(v0, is_call):
    forward, maturity, rate = 72.0, 0.35, 0.06
    strikes = np.linspace(40, 100, 19)
    params = BatesParams(lam=2.1, kbar=-0.12, delta=0.25)
    count_mean = params.lam * maturity
    expected = np.zeros_like(strikes)
    for count in range(32):
        conditional_forward = forward * exp(-count_mean * params.kbar) * (1 + params.kbar)**count
        conditional_variance = v0 + count * params.delta**2 / maturity
        if conditional_variance:
            conditional = _black_reference(conditional_forward, strikes, maturity, rate, sqrt(conditional_variance), is_call)
        else:
            sign = 1 if is_call else -1
            conditional = exp(-rate * maturity) * np.maximum(sign * (conditional_forward - strikes), 0)
        expected += poisson.pmf(count, count_mean) * conditional
    actual = price(forward, strikes, maturity, rate, v0, params, is_call)
    np.testing.assert_allclose(actual, expected, atol=3e-9, rtol=0)
    _assert_parity(forward, strikes, maturity, rate, v0, params)


@pytest.mark.parametrize("v0, params", CASES)
def test_put_call_parity_monotonicity_convexity_and_bounds(v0, params):
    forward, rate = 100.0, -0.01
    strikes = np.linspace(25, 220, 91)
    for maturity in (0.0, 7/365, 0.33, 1.5):
        _assert_parity(forward, strikes, maturity, rate, v0, params)
        discount = exp(-rate * maturity)
        for side in (1, -1):
            value = price(forward, strikes, maturity, rate, v0, params, side == 1)
            assert np.all(side * np.diff(value) <= 1e-10)
            assert np.all(np.diff(value, n=2) >= -1e-10)
            assert np.all(value >= discount * np.maximum(side * (forward - strikes), 0) - 1e-12)
            upper = forward if side == 1 else strikes
            assert np.all(value <= discount * upper + 1e-10)


@pytest.mark.parametrize("v0, params", CASES)
def test_quadrature_against_adaptive_inversion(v0, params):
    forward, rate = 110.0, 0.035
    for maturity in (0.06, 0.53, 1.5):
        for strike in (0.82 * forward, forward, 1.30 * forward):
            def integrand(u, shifted):
                phase = np.exp(-1j * u * log(strike / forward))
                return (phase * characteristic(u - 1j * shifted, maturity, v0, params)).imag / u

            p2, p1 = [0.5 + quad(integrand, 0, np.inf, args=(q,), epsabs=1e-10, limit=500)[0] / pi for q in (0, 1)]
            expected = exp(-rate * maturity) * (forward * p1 - strike * p2)
            assert abs(price(forward, strike, maturity, rate, v0, params) - expected) < 1e-6 * forward


@pytest.mark.parametrize("v0, params", CASES)
def test_quantlib_bates_engine(v0, params):
    rate, carry, spot = 0.035, -0.016, 100
    reference_date = ql.Date(5, ql.March, 2025)
    strikes = np.array([65, 83, 100, 115, 145])
    day_count = ql.Actual365Fixed()
    rf = ql.YieldTermStructureHandle(ql.FlatForward(reference_date, rate, day_count))
    dividend = ql.YieldTermStructureHandle(ql.FlatForward(reference_date, rate - carry, day_count))
    # QuantLib requires strictly positive intensity and jump dispersion.
    # Its near-zero jump case approaches the pure SV limit at the comparison tolerance.
    if params.lam == 0:
        params = replace(params, lam=1e-12, delta=0.1)
    nu = log(1 + params.kbar) - params.delta**2 / 2
    process = ql.BatesProcess(
        rf, dividend, ql.QuoteHandle(ql.SimpleQuote(spot)), v0,
        params.beta, params.alpha / params.beta, params.sigma_v, params.rho,
        params.lam, nu, params.delta,
    )
    model = ql.BatesModel(process)
    engine = ql.BatesEngine(model, 1e-9, 10000)
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    try:
        settings.evaluationDate = reference_date
        for days in (18, 91, 547):
            expiry = reference_date + days
            maturity = day_count.yearFraction(reference_date, expiry)
            forward = spot * exp(carry * maturity)
            exercise = ql.EuropeanExercise(expiry)
            for is_call in (True, False):
                option_type = ql.Option.Call if is_call else ql.Option.Put
                expected = []
                for strike in strikes:
                    option = ql.VanillaOption(ql.PlainVanillaPayoff(option_type, float(strike)), exercise)
                    option.setPricingEngine(engine)
                    expected.append(option.NPV())
                actual = price(forward, strikes, maturity, rate, v0, params, is_call)
                np.testing.assert_allclose(actual, expected, atol=1e-6 * forward, rtol=0)
            _assert_parity(forward, strikes, maturity, rate, v0, params)
    finally:
        settings.evaluationDate = previous_date


def test_monte_carlo_one_million_full_truncation_paths():
    params = BatesParams(alpha=0.126, beta=2.1, sigma_v=0.43, rho=-0.58, lam=1.5, kbar=-0.10, delta=0.21)
    forward, maturity, rate, v0 = 100.0, 0.42, 0.035, 0.06
    n_paths, steps, batch_size = 1_000_000, 256, 50_000
    rng = np.random.default_rng(20261204)
    strikes = np.array([95.0, 108.0])
    signs = np.array([-1, 1])
    dt = maturity / steps
    orthogonal = sqrt(1 - params.rho**2)
    jump_mean = log(1 + params.kbar) - params.delta**2 / 2
    sums, squared_sums = np.zeros((2, len(strikes)))
    for _ in range(n_paths // batch_size):
        variance = np.full(batch_size, v0)
        terminal_log = np.full(batch_size, log(forward) - params.lam * params.kbar * maturity)
        for _ in range(steps):
            positive = np.maximum(variance, 0.0)
            root = np.sqrt(positive * dt)
            variance_shock = rng.standard_normal(batch_size)
            orthogonal_shock = rng.standard_normal(batch_size)
            terminal_log += -0.5 * positive * dt + root * (params.rho * variance_shock + orthogonal * orthogonal_shock)
            variance += (params.alpha - params.beta * positive) * dt + params.sigma_v * root * variance_shock
        # Poisson jumps are independent of diffusion. Their exact terminal
        # sum needs only one Poisson draw and one conditional normal draw.
        jumps = rng.poisson(params.lam * maturity, batch_size)
        terminal_log += jumps * jump_mean + np.sqrt(jumps) * params.delta * rng.standard_normal(batch_size)
        terminal = np.exp(terminal_log)
        values = exp(-rate * maturity) * np.maximum(signs * (terminal[:, None] - strikes), 0.0)
        sums += values.sum(axis=0)
        squared_sums += np.square(values).sum(axis=0)
    mean = sums / n_paths
    se = np.sqrt((squared_sums / n_paths - mean**2) / (n_paths - 1))
    actual = price(forward, strikes, maturity, rate, v0, params, signs == 1)
    assert np.all(np.abs(actual - mean) <= 3 * se), (actual, mean, se)
    _assert_parity(forward, strikes, maturity, rate, v0, params)


def test_physical_measure_affine_characteristic():
    v0, params = CASES[-1]
    t, drift, variance_drift = 0.65, 0.025, 0.12 - 0.5
    frequencies = np.array([0, 0.15, 2.0, 7.0 - 1j])
    z = 1j * frequencies
    initial = np.zeros(2 * len(z), dtype=complex)
    n = len(z)

    def equations(_time, state):
        d = state[:n]
        d_rate = 0.5 * params.sigma_v**2 * d**2 + (params.rho * params.sigma_v * z - params.beta) * d
        d_rate += z * (0.5 * z + variance_drift)
        return np.r_[d_rate, params.alpha * d]

    reference = solve_ivp(equations, (0, t), initial, rtol=1e-11, atol=1e-13, method="DOP853").y[:, -1]
    jumps = params.lam * t * (np.exp(z * (log(1 + params.kbar) + 0.5 * params.delta**2 * (z - 1))) - 1)
    expected = reference[n:] + reference[:n] * v0 + z * (drift - params.lam * params.kbar) * t + jumps
    actual = log_characteristic(frequencies, t, v0, params, drift=drift, variance_drift=variance_drift)
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
    c, d = log_characteristic_affine(frequencies, t, params, drift=drift, variance_drift=variance_drift)
    np.testing.assert_array_equal(actual, c + d * v0)
    np.testing.assert_allclose(characteristic([0, -1j], t, v0, params), [1, 1], atol=2e-15, rtol=0)


def test_submodels_average_variance_and_cumulants():
    v0, params = CASES[1]
    t, drift = 0.45, 0.028
    w = (1 - exp(-t * params.beta)) / (t * params.beta)
    variance = v0 * w + params.alpha / params.beta * (1 - w)
    jump_mean = log(1 + params.kbar) - params.delta**2 / 2
    assert jump_variance(params) == pytest.approx(params.lam * (jump_mean**2 + params.delta**2))
    assert half_life_months(params.beta) == pytest.approx(12 * log(2) / params.beta)
    assert np.isinf(half_life_months(0))
    assert expected_average_variance(t, v0, params) == pytest.approx(variance + jump_variance(params))
    assert expected_average_variance(t, v0, replace(params, beta=0)) == pytest.approx(v0 + params.alpha * t / 2 + jump_variance(params))
    assert restrict_model(params, "BS") == BatesParams()
    assert restrict_model(params, "SVJD") == params
    for model in ("DV", "DVJD", "SV"):
        restricted = restrict_model(params, model)
        assert (restricted.alpha, restricted.beta) == (params.alpha, params.beta)
        assert restricted.lam == (params.lam if model == "DVJD" else 0)
        assert restricted.sigma_v == (params.sigma_v if model == "SV" else 0)

    dvjd = restrict_model(params, "DVJD")
    deterministic_k = cumulants(t, v0, dvjd, drift=drift)
    expected = np.array([
        (drift - 0.5 * variance + params.lam * (jump_mean - params.kbar)) * t,
        (variance + jump_variance(params)) * t,
        params.lam * t * (jump_mean**3 + 3 * jump_mean * params.delta**2),
        params.lam * t * (jump_mean**4 + 6 * jump_mean**2 * params.delta**2 + 3 * params.delta**4),
    ])
    np.testing.assert_allclose(deterministic_k, expected, atol=1e-14, rtol=0)

    sv = replace(restrict_model(params, "SV"), rho=0)

    def variance_integral(s):
        decay = exp(-params.beta * s)
        variance_at_s = (v0 * decay + params.alpha / (2 * params.beta) * (1 - decay))
        variance_at_s *= params.sigma_v**2 * (1 - decay) / params.beta
        return variance_at_s * (1 - exp(-params.beta * (t - s))) / params.beta

    integrated_variance_of_variance = 2 * quad(variance_integral, 0, t)[0]
    output = cumulants([[0], [t]], [v0, v0], sv, variance_drift=0)
    expected_sv = np.array([0, variance * t, 0, 3 * integrated_variance_of_variance])
    np.testing.assert_allclose(output[0], 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(output[1], [expected_sv, expected_sv], atol=1e-12, rtol=0)
