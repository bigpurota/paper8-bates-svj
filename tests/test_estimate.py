import numpy as np
import pytest

from src.estimate import OptionPanel, _PreparedPanel, fit, moving_block_bootstrap, wednesday_bootstrap_panels
from src.pricing import BatesParams, price, restrict_model


TRUE = BatesParams(.32, 1.15, .55, -.29, .65, -.10, .30)


def make_panel(params, *, noise=0., duplicates=1, weekly_gaps=False):
    n = 8
    start = np.datetime64("2024-12-04")
    offsets = np.arange(n) + (np.arange(n) >= 3) * weekly_gaps
    days = start + 7 * offsets
    v0 = np.linspace(.18, .54, n)
    t, k, is_call = (v.ravel() for v in np.meshgrid(
        [.08, .24, .45], np.exp(np.linspace(-.44, .44, 13)), [False, True], indexing="ij",
    ))
    t, k, is_call = [np.tile(v, n * duplicates) for v in (t, k, is_call)]
    day = np.repeat(days, len(t) // n)
    state = np.repeat(v0, len(t) // n)
    rng = np.random.default_rng(815)
    rate = rng.uniform(-.01, .06, size=len(t))
    y = price(1., k, t, rate, state, params, is_call) + noise * rng.standard_normal(len(t))
    rows = rng.permutation(len(t))
    return OptionPanel(day[rows], t[rows], k[rows], rate[rows], is_call[rows], y[rows]), v0


@pytest.mark.parametrize("model", ["BS", "DV", "DVJD", "SV", "SVJD"])
def test_noiseless_panel_recovers_structure_and_states(model):
    params = restrict_model(TRUE, model)
    panel, v0 = make_panel(params)
    result = fit(panel, model)
    assert result.success, result.message
    np.testing.assert_allclose(result.variance, v0, atol=1e-6)
    np.testing.assert_allclose(result.fitted, panel.premium_over_forward, atol=1e-7)
    np.testing.assert_allclose(result.residuals, panel.premium_over_forward - result.fitted)
    for name in result.se:
        assert getattr(result.params, name) == pytest.approx(getattr(params, name), abs=4e-4)


def test_fourier_values_and_variance_derivative_agree_with_pricer():
    panel, variance = make_panel(TRUE, duplicates=2)
    # Distinct intraday maturities and strikes exercise the irregular grid.
    k = panel.strike_over_forward * np.exp(np.linspace(-.005, .005, len(panel.day)))
    t = panel.maturity + np.linspace(-.002, .002, len(panel.day))
    prepared = _PreparedPanel(OptionPanel(panel.day, t, k, panel.rate,
                                         panel.is_call, panel.premium_over_forward))
    value, dv = prepared.surface(TRUE, variance)
    np.testing.assert_allclose(prepared.raw_fitted(value), price(
        1., k, t, panel.rate, variance[prepared.row_day], TRUE, panel.is_call,
    ), atol=2e-9)
    step = 1e-5
    plus = prepared.surface(TRUE, variance + step, derivative=False)
    minus = prepared.surface(TRUE, variance - step, derivative=False)
    np.testing.assert_allclose(dv, (plus - minus) / (2 * step), atol=1e-8)


def test_daily_profile_recovers_from_vanishing_vega_at_initial_guess():
    day = np.array(["2024-12-04"], dtype="datetime64[D]")
    black = BatesParams()
    premium = price(1, 1.65, .15, 0, .66, black)
    panel = _PreparedPanel(OptionPanel(day, [.15], [1.65], [0.], [True], [premium]))
    variance, fitted, _ = panel.profile(black, np.array([.0001]))
    np.testing.assert_allclose(variance, [.66], atol=1e-7)
    np.testing.assert_allclose(fitted, [premium], atol=1e-8)


def test_intraday_grouping_does_not_interpolate_across_near_expiry_scale():
    t = np.geomspace(.01, .99, 60) / 365
    k = np.exp(.8 * np.sqrt(t))
    day = np.full(len(t), np.datetime64("2024-12-04"))
    premium = price(1, k, t, 0, .3, TRUE, order=512)
    prepared = _PreparedPanel(OptionPanel(day, t, k, np.zeros(len(t)), np.ones(len(t), bool), premium))
    fitted = prepared.raw_fitted(prepared.surface(TRUE, np.array([.3]), derivative=False))
    np.testing.assert_allclose(fitted, premium, atol=2e-9, rtol=0)


def test_cluster_covariance_and_bootstrap_preserve_whole_week_groups():
    params = restrict_model(TRUE, "SV")
    panel, _ = make_panel(params, noise=.0006, duplicates=2, weekly_gaps=True)
    result = fit(panel, "SV")
    assert result.success and result.covariance.shape == (4, 4)
    np.testing.assert_allclose(list(result.se.values()), np.sqrt(np.diag(result.covariance)))
    assert np.all(np.linalg.eigvalsh(result.covariance) > 0)
    samples = list(wednesday_bootstrap_panels(panel, repetitions=4, block_length_weeks=3, seed=2))
    for sample in samples:
        for day in np.unique(sample.day):
            rows = sample.premium_over_forward[sample.day == day]
            assert any(np.array_equal(rows, panel.premium_over_forward[panel.day == original])
                       for original in np.unique(panel.day))
    bootstrap = moving_block_bootstrap(panel, result, repetitions=4, block_length_weeks=3, seed=2)
    assert bootstrap.names == tuple(result.se)
    assert bootstrap.success.sum() >= 3
    assert np.all(np.asarray(list(bootstrap.se.values())) > 0)


def test_irregular_strike_projection_certifies_price_vega_and_adjoint():
    rng = np.random.default_rng(349)
    count = 320
    t = (8.625 - rng.uniform(0, .125, count)) / 365
    k = np.exp(rng.uniform(-1.77, 1.77, count) * np.sqrt(t))
    day = np.full(count, np.datetime64("2025-01-08"))
    call = k >= 1
    baseline = price(1, k, t, 0, .36, BatesParams(), call)
    prepared = _PreparedPanel(OptionPanel(day, t, k, np.zeros(count), call, baseline))
    assert len(prepared.groups) == 1
    _, group = prepared.groups[0]

    cases = (
        (TRUE, .36, 550, True),
        (BatesParams(24., 25., 4., .995, 60., .01, 1.4), .0001, 2000, False),
        (BatesParams(24., 25., 4., -.995, 60., -.02, 1.4), 16., 500, True),
    )
    states = np.arange(0, count, 10)
    quote_weights = rng.normal(size=count)
    for params, v0, upper, accepted in cases:
        v = np.array([v0])
        setup = group.setup(params, v0)
        u, _, phase, *_ = setup
        kernel, dv_kernel, node_phase = group._kernels(v, setup, derivative=True)
        assert (node_phase is not None) == accepted
        expected_direct = group._project(np.stack((kernel, dv_kernel)), u, phase, None)
        actual = np.stack(group.evaluate(v, setup, True))
        np.testing.assert_allclose(actual[0] - group.baseline, expected_direct[0], atol=3e-13, rtol=0)
        np.testing.assert_allclose(actual[1], expected_direct[1], atol=3e-11, rtol=0)
        reference = price(
            1, prepared.strike[states], prepared.time[states], 0, v0, params,
            prepared.strike[states] >= 1, order=1600, upper=upper,
        )
        np.testing.assert_allclose(actual[0, states], reference, atol=1e-8, rtol=0)
        step = min(1e-5, v0 * 1e-3)
        plus = price(
            1, prepared.strike[states], prepared.time[states], 0, v0 + step, params,
            prepared.strike[states] >= 1, order=1600, upper=upper,
        )
        minus = price(
            1, prepared.strike[states], prepared.time[states], 0, v0 - step, params,
            prepared.strike[states] >= 1, order=1600, upper=upper,
        )
        np.testing.assert_allclose(actual[1, states], (plus - minus) / (2 * step), atol=1e-7, rtol=0)
        second_params = BatesParams(params.alpha, params.beta + .01, params.sigma_v, params.rho,
                                   params.lam, params.kbar, params.delta)
        trial = [params, second_params]
        expected = [quote_weights @ (prepared.surface(p, v, derivative=False) - group.baseline) for p in trial]
        actual_weights = prepared.weighted_fourier_corrections(trial, v, quote_weights)
        np.testing.assert_allclose(actual_weights, expected, atol=1e-12, rtol=0)


def test_narrow_mark_dvjd_at_bounds_matches_conditional_black_series():
    from scipy.stats import poisson

    t = np.array([.02, .02001, .022, .024])
    k = np.array([.91865, 1.08856, .77526, 1.04])
    v = np.array([.03])
    day = np.full(t.size, np.datetime64("2025-01-08"))
    params = BatesParams(1e-5, .001, lam=60, kbar=-.85, delta=.003)
    call = k >= 1
    decay = -np.expm1(-params.beta * t) / params.beta
    diffusion = v[0] * decay + params.alpha * (t - decay) / params.beta

    def series(variance):
        result = np.zeros_like(k)
        for count in range(32):
            conditional_forward = np.exp(-params.lam * t * params.kbar) * (1 + params.kbar)**count
            conditional_variance = variance + count * params.delta**2
            conditional_value = price(conditional_forward, k, 1., 0., conditional_variance, BatesParams(), call)
            result += poisson.pmf(count, params.lam * t) * conditional_value
        return result

    reference = series(diffusion)
    prepared = _PreparedPanel(OptionPanel(day, t, k, np.zeros_like(t), call, reference))
    value, dv = prepared.surface(params, v)
    np.testing.assert_allclose(value, reference, atol=1e-12, rtol=0)
    shift = 1e-6 * decay
    np.testing.assert_allclose(dv, (series(diffusion + shift) - series(diffusion - shift)) / 2e-6,
                               atol=1e-8, rtol=0)


def test_narrow_mark_svjd_resolves_jump_oscillation_at_short_maturity():
    rng = np.random.default_rng(349)
    t = (8.625 - rng.uniform(0, .125, 160)) / 365
    k = np.exp(rng.uniform(-1.77, 1.77, t.size) * np.sqrt(t))
    call = k >= 1
    baseline = price(1, k, t, 0, .36, BatesParams(), call)
    panel = _PreparedPanel(OptionPanel(np.full(t.size, np.datetime64("2025-01-08")), t, k,
                                        np.zeros_like(t), call, baseline))
    params = BatesParams(1e-5, .001, .005, 0., 60., -.85, .003)
    value = panel.surface(params, np.array([.03]), derivative=False)
    reference = price(1, panel.strike[::8], panel.time[::8], 0, .03, params,
                      panel.strike[::8] >= 1, order=1600, upper=550)
    np.testing.assert_allclose(value[::8], reference, atol=2e-7, rtol=0)
