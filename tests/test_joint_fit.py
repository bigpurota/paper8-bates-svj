import numpy as np
import pytest
from scipy.stats import chi2

from src.estimate import OptionPanel, _PreparedPanel
from src.joint_fit import _JointObjective, _simulate_under_svc, _summarize_lr, joint_comparison
from src.pricing import BatesParams, jump_variance, price
from src.vol_timeseries import cir_loglik, simulate_cir


@pytest.fixture(scope="module")
def synthetic_panel():
    rng = np.random.default_rng(42)
    offsets = np.r_[0, 7, 14, 21, 28, 42, 49, 56, 63, 70, 77, 84]
    days = np.datetime64("2025-01-08") + offsets
    t = np.repeat([.07, .28], 9)
    strike = np.tile(np.linspace(.82, 1.18, 9), 2)
    call = strike >= 1
    params = BatesParams(.32, 1.6, .48, -.35, 1.1, -.06, .30)
    physical = (params.alpha, 2.5, params.sigma_v)
    path = simulate_cir(physical, .28, np.diff(offsets) / 365, rng)
    values = price(1, strike, t, .03, path[:, None], params, call)
    observed = values + rng.normal(0, .0018, values.shape)
    shape = values.shape
    panel = OptionPanel(
        np.repeat(days, len(strike)), np.tile(t, len(days)), np.tile(strike, len(days)),
        np.full(np.prod(shape), .03), np.tile(call, len(days)), observed.ravel(),
    )
    return panel, params, physical, path


@pytest.mark.parametrize("model", ["SV_unrestricted", "SVC", "SVJDC"])
def test_objective_score_and_components(model, synthetic_panel):
    panel, params, physical, path = synthetic_panel
    prepared = _PreparedPanel(panel)
    dt = np.diff(prepared.days).astype(int) / 365
    target = _JointObjective(prepared, dt, model)
    coordinates = target.encode(params, physical, path)
    value, gradient = target.value_and_score(coordinates)
    option_ll, cir_ll, sse, *_ = target.components(coordinates)
    raw_option_values = price(1, panel.strike_over_forward, panel.maturity, panel.rate,
                              path[prepared.row_day], target.option_params(coordinates), panel.is_call)
    raw_sse = np.sum((raw_option_values - panel.premium_over_forward)**2)
    assert sse == pytest.approx(raw_sse, rel=2e-7)
    assert value == pytest.approx(option_ll + cir_ll)
    assert cir_ll == pytest.approx(cir_loglik(physical, path, dt))

    def objective(x):
        options, transitions, *_ = target.components(x)
        return options + transitions

    check = []
    for index in range(len(coordinates)):
        shift = np.zeros_like(coordinates)
        shift[index] = 4e-6
        check.append((objective(coordinates + shift) - objective(coordinates - shift)) / (2 * shift[index]))
    np.testing.assert_allclose(gradient, check, atol=3e-4, rtol=3e-5)


def test_exactly_nested_and_boundary_intensity_score(synthetic_panel):
    panel, params, physical, path = synthetic_panel
    prepared = _PreparedPanel(panel)
    dt = np.diff(prepared.days).astype(int) / 365
    no_jump = BatesParams(params.alpha, params.beta, params.sigma_v, params.rho)
    svc = _JointObjective(prepared, dt, "SVC")
    free = _JointObjective(prepared, dt, "SV_unrestricted")
    alt = _JointObjective(prepared, dt, "SVJDC")
    svc_x = svc.encode(no_jump, physical, path)
    for kbar in (-.25, .02, .10):
        jump_seed = BatesParams(params.alpha, params.beta, params.sigma_v, params.rho, 0, kbar, .3)
        alt_x = alt.encode(jump_seed, physical, path)
        assert alt.option_params(alt_x).lam == 0
        assert alt.components(alt_x)[:3] == pytest.approx(svc.components(svc_x)[:3], rel=1e-12)
        assert free.components(free.encode(no_jump, physical, path))[:3] == pytest.approx(
            svc.components(svc_x)[:3], rel=1e-12,
        )
        assert alt.value_and_score(alt_x)[1][5:7] == pytest.approx([0., 0.], abs=1e-12)
        shift = alt_x.copy()
        step = 2e-6
        shift[4] = step
        first = sum(alt.components(shift)[:2]) - sum(alt.components(alt_x)[:2])
        shift[4] *= 2
        second = sum(alt.components(shift)[:2]) - sum(alt.components(alt_x)[:2])
        assert alt.value_and_score(alt_x)[1][4] == pytest.approx((2 * first - .5 * second) / step, abs=1e-5)


def test_bootstrap_p_calibration_and_accounting():
    full = _summarize_lr(3., [0., 1., 3., 4.], df=2)
    assert full.p_value == .6
    assert full.p_chi2 == pytest.approx(chi2.sf(3., 2))
    assert full.bootstrap_completed == 4
    assert full.mc_interval[0] < .6 < full.mc_interval[1]
    misses = _summarize_lr(3., [*np.zeros(9), np.nan])
    assert misses.p_value == 2 / 11
    assert np.isnan(misses.p_chi2)
    assert np.isnan(_summarize_lr(3., [0., np.nan]).p_value)


def test_joint_fit_recovers_constraints_and_refits_parametric_bootstrap(synthetic_panel):
    panel, *_ = synthetic_panel
    result = joint_comparison(panel, bootstrap_repetitions=1, seed=2031)
    assert result.svc.success, result.svc.message
    assert result.sv_unrestricted.success, result.sv_unrestricted.message
    assert result.svjdc.success, result.svjdc.message
    for constrained in (result.svc, result.svjdc):
        assert constrained.params.alpha == constrained.alpha_physical
        assert constrained.params.sigma_v == constrained.sigma_v_physical
        assert constrained.params.beta != pytest.approx(constrained.beta_physical)
    assert result.r7.statistic == pytest.approx(2 * (result.sv_unrestricted.loglik - result.svc.loglik))
    assert result.r9.statistic == pytest.approx(2 * (result.svjdc.loglik - result.svc.loglik))
    assert result.svjdc.sqrt_jump_variance == pytest.approx(np.sqrt(jump_variance(result.svjdc.params)))
    assert result.r7.bootstrap_completed == result.r9.bootstrap_completed == 1
    assert result.r7.p_value in (.5, 1.)
    assert result.r9.p_value in (.5, 1.)
    prepared = _PreparedPanel(panel)
    dt = np.diff(prepared.days).astype(int) / 365
    sample_a = _simulate_under_svc(prepared, dt, result.svc, 123)
    sample_b = _simulate_under_svc(prepared, dt, result.svc, 123)
    np.testing.assert_array_equal(sample_a.premium_over_forward, sample_b.premium_over_forward)
    np.testing.assert_array_equal(sample_a.maturity, panel.maturity)
    assert not np.array_equal(sample_a.premium_over_forward, panel.premium_over_forward)


def test_r7_only_draws_match_joint_comparison(synthetic_panel):
    from dataclasses import asdict

    from src.r7_calibration import _draw, _restore_svc

    panel = synthetic_panel[0]
    comparison = joint_comparison(panel, bootstrap_repetitions=2, seed=11)
    prepared = _PreparedPanel(panel)
    dt = np.diff(prepared.days).astype(int) / 365
    state = dict(params=asdict(comparison.svc.params), physical=list(comparison.svc.physical_params),
                 variance=comparison.svc.variance.tolist(), option_noise_sd=float(comparison.svc.option_noise_sd))
    svc = _restore_svc(prepared, dt, state)
    seeds = np.random.SeedSequence(11).spawn(2)
    for index, seed in enumerate(seeds):
        expected = comparison.r7.bootstrap_lr[index]
        got = _draw((panel, dt, svc, seed, 550, 150))["lr"]
        if np.isfinite(expected):
            assert got == pytest.approx(expected, rel=0, abs=1e-9)
        else:
            assert got is None
