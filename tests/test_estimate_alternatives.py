import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import multivariate_normal

from src.estimate import OptionPanel, _PreparedPanel, fit
from src.estimate_alternatives import (
    GLSPanel, NoiseModel, black_implied_vol, estimate_noise, fit_gls, fit_gls_fixed_noise, fit_iv_weighted,
    fit_weighted, iv_vega, ols_at, ols_fit,
)
from src.pricing import BatesParams, price

SV_TRUE = BatesParams(.32, 1.15, .55, -.29)
SVJD_TRUE = BatesParams(.32, 1.15, .55, -.29, .65, -.10, .30)


def synthetic(params, *, n_days=12, trades=3, trade_sd=1e-4, shock_sd=1e-4, ar=.7, corr=.3, seed=7, drop_week=None):
    """Panel with 20 Bates-style groups and AR(1) group-day shocks (eq. 23)."""
    rng = np.random.default_rng(seed)
    weeks = np.arange(n_days + (drop_week is not None))
    if drop_week is not None:
        weeks = weeks[weeks != drop_week]
    days = np.datetime64("2025-01-01") + 7 * weeks
    v0 = .3 * np.exp(.35 * np.sin(np.arange(n_days)))
    t, m, call = (x.ravel() for x in np.meshgrid([.07, .3], np.linspace(-1.6, 1.6, 11), [False, True], indexing="ij"))
    k = np.exp(m * .55 * np.sqrt(t))
    group = np.searchsorted([-.9, -.3, .3, .9], m) + 5 * ((t > .25).astype(int) + 2 * (~call).astype(int))
    groups = np.unique(group)
    gidx = np.searchsorted(groups, group)
    chol = np.linalg.cholesky(np.full((len(groups),) * 2, corr) + (1 - corr) * np.eye(len(groups)))
    u = np.empty((weeks[-1] + 1, len(groups)))
    u[0] = chol @ rng.standard_normal(len(groups))
    for w in range(1, len(u)):
        u[w] = ar * u[w - 1] + np.sqrt(1 - ar**2) * (chol @ rng.standard_normal(len(groups)))
    u *= shock_sd
    y = [price(1., k, t, .02, v0[d], params, call)[None, :] + u[weeks[d], gidx]
         + trade_sd * rng.standard_normal((trades, len(k))) for d in range(n_days)]
    size = n_days * trades * len(k)
    perm = rng.permutation(size)
    tile = lambda a: np.tile(a, n_days * trades)[perm]
    panel = OptionPanel(np.repeat(days, trades * len(k))[perm], tile(t), tile(k), np.full(size, .02), tile(call),
                        np.concatenate([row.ravel() for row in y])[perm])
    return panel, tile(group), v0


def _errors(params, truth=SV_TRUE):
    return np.array([abs(params.alpha / truth.alpha - 1), abs(params.beta / truth.beta - 1),
                     abs(params.sigma_v / truth.sigma_v - 1), abs(params.rho - truth.rho)])


def test_implied_vol_and_vega_invert_the_black_pricer():
    rng = np.random.default_rng(3)
    n = 60
    t, k, sigma = rng.uniform(.02, .5, n), np.exp(rng.uniform(-.4, .4, n)), rng.uniform(.3, 1.2, n)
    call, rate = rng.random(n) < .5, rng.uniform(0, .05, n)
    premium = price(1., k, t, rate, sigma**2, BatesParams(), call)
    panel = OptionPanel(np.full(n, np.datetime64("2025-01-01")), t, k, rate, call, premium)
    iv, ok = black_implied_vol(panel)
    assert ok.all()
    np.testing.assert_allclose(iv, sigma, rtol=1e-9)
    vega, info = iv_vega(panel, floor_fraction=0.)
    step = 1e-5
    fd = (price(1., k, t, rate, (sigma + step)**2, BatesParams(), call)
          - price(1., k, t, rate, (sigma - step)**2, BatesParams(), call)) / (2 * step)
    np.testing.assert_allclose(vega, fd, rtol=1e-6)
    assert info["n_iv_fallback"] == 0


@pytest.mark.parametrize("model, truth, rel", [("SV", SV_TRUE, 1e-5), ("SVJD", SVJD_TRUE, 2e-3)])
def test_constant_vega_weights_reproduce_ols(model, truth, rel):
    panel, _, _ = synthetic(truth, n_days=8, trades=2)
    ols = fit(panel, model)
    weighted = fit_weighted(panel, model, np.full(len(panel.day), 37.), starts=[None] if model == "SV" else None)
    # Only the optimizer's stopping point can differ (its tolerances are not exactly scale free).
    for name in ols.se:
        assert getattr(weighted.params, name) == pytest.approx(getattr(ols.params, name), rel=rel, abs=1e-7)
    assert weighted.objective == pytest.approx(37. * ols.sse, rel=1e-7)
    # Var(e_i) = s^2 / w_i with constant w is the iid model.
    assert weighted.loglik == pytest.approx(ols.loglik, abs=1e-4)
    np.testing.assert_allclose(weighted.variance, ols.variance, rtol=rel)


def _trade_covariance(panel, group_id, noise):
    """Independent construction of Cov(e) from the VAR(1) of eq. (23)."""
    week = ((panel.day - panel.day.min()).astype(int) // 7)
    g = np.searchsorted(noise.groups, group_id)
    sd = np.sqrt(noise.shock_variance * (1 - noise.ar1**2))
    corr = np.full((len(sd),) * 2, noise.correlation)
    np.fill_diagonal(corr, 1)
    phi = np.diag(noise.ar1)
    gamma0 = solve_discrete_lyapunov(phi, corr * np.outer(sd, sd))
    cov = np.empty((len(g), len(g)))
    for i in range(len(g)):
        for j in range(len(g)):
            lag = week[i] - week[j]
            block = np.linalg.matrix_power(phi, lag) @ gamma0 if lag >= 0 else gamma0 @ np.linalg.matrix_power(phi, -lag)
            cov[i, j] = block[g[i], g[j]]
    return cov + np.diag(noise.trade_variance[g])


def test_gls_loglik_is_exact_gaussian_density_of_residuals():
    panel, group, _ = synthetic(SV_TRUE, n_days=5, trades=2, drop_week=2)
    rows = np.random.default_rng(1).choice(len(group), 90, replace=False)
    panel, group = panel.take(rows), group[rows]
    groups = np.unique(group)
    rng = np.random.default_rng(2)
    noise = NoiseModel(groups, rng.uniform(.5, 2, len(groups)), rng.uniform(0, 3, len(groups)),
                       rng.uniform(-.6, .9, len(groups)), .35, None)
    gls = GLSPanel(_PreparedPanel(panel), group, noise)
    e = rng.standard_normal(len(group))
    expected = multivariate_normal(np.zeros(len(e)), _trade_covariance(panel, group, noise)).logpdf(e)
    assert gls.loglik(e) == pytest.approx(expected, rel=1e-10)


def test_gls_with_iid_equal_noise_equals_ols():
    panel, group, _ = synthetic(SV_TRUE, n_days=8, trades=2)
    prepared = _PreparedPanel(panel)
    ols = ols_fit(panel, "SV")
    sigma2 = ols.objective / len(group)
    gls = GLSPanel(prepared, group, NoiseModel.iid(np.unique(group), sigma2))
    # Objective equals SSE / sigma^2 and the likelihood is the iid Gaussian one at every point.
    for params in (ols.params, SV_TRUE):
        point = ols_at(prepared, "SV", params)
        white = gls.whiten(point.residuals)
        assert white @ white * sigma2 == pytest.approx(point.objective, rel=1e-10)
    assert gls.loglik(ols.residuals) == pytest.approx(ols.loglik, abs=1e-7)
    result = fit_gls_fixed_noise(prepared, gls, "SV", [SV_TRUE], ols.variance)
    for name in ("alpha", "beta", "sigma_v", "rho"):
        assert getattr(result.params, name) == pytest.approx(getattr(ols.params, name), rel=2e-5)
    np.testing.assert_allclose(result.variance, ols.variance, rtol=1e-6)
    assert result.loglik == pytest.approx(ols.loglik, abs=1e-6)


def test_gls_profile_equals_daily_profile_without_group_shocks():
    panel, group, _ = synthetic(SV_TRUE, n_days=6, trades=2)
    prepared = _PreparedPanel(panel)
    gls = GLSPanel(prepared, group, NoiseModel.iid(np.unique(group), 1e-8))
    expected, _, _ = prepared.profile(SV_TRUE, prepared.bs_variance)
    variance, _, _ = gls.profile(SV_TRUE, prepared.bs_variance * 1.3)
    np.testing.assert_allclose(variance, expected, rtol=1e-7)


def test_noise_model_recovers_group_ar1_and_common_correlation():
    rng = np.random.default_rng(11)
    groups, weeks, per_cell = 8, 90, 4
    ar, corr, shock_sd, trade_sd = .7, .3, 1., .8
    chol = np.linalg.cholesky(np.full((groups, groups), corr) + (1 - corr) * np.eye(groups))
    u = np.empty((weeks, groups))
    u[0] = chol @ rng.standard_normal(groups)
    for w in range(1, weeks):
        u[w] = ar * u[w - 1] + np.sqrt(1 - ar**2) * chol @ rng.standard_normal(groups)
    observed = rng.random((weeks, groups)) < .8
    week, group = (x[observed] for x in np.meshgrid(np.arange(weeks), np.arange(groups), indexing="ij"))
    week, group = np.repeat(week, per_cell), np.repeat(group, per_cell)
    residual = shock_sd * u[week, group] + trade_sd * rng.standard_normal(len(week))
    day = np.datetime64("2025-01-01") + 7 * week
    noise = estimate_noise(day, group, residual)
    assert np.median(noise.ar1) == pytest.approx(ar, abs=.12)
    assert noise.correlation == pytest.approx(corr, abs=.12)
    np.testing.assert_allclose(noise.trade_variance, trade_sd**2, rtol=.2)
    assert np.median(noise.shock_variance) == pytest.approx(shock_sd**2, rel=.4)
    diagonal = estimate_noise(day, group, residual, common_correlation=False)
    assert diagonal.correlation == 0


def test_gls_and_iv_weighted_recover_truth_comparably_to_ols():
    panel, group, v0 = synthetic(SV_TRUE, n_days=12, trades=3, seed=8)
    ols = ols_fit(panel, "SV")
    reference = ols_fit(panel, "SVJD", compute_se=False).fitted
    iv = fit_iv_weighted(panel, "SV", reference_premium=reference, starts=[ols.params])
    own = fit_iv_weighted(panel, "SV", starts=[ols.params])
    gls, noise = fit_gls(panel, group, "SV", ols=ols)
    assert all(result.success for result in (ols, iv, own, gls))
    base = _errors(ols.params)
    assert base.max() < .1
    for result in (iv, own, gls):
        assert np.all(_errors(result.params) <= np.maximum(2.5 * base, .08)), (result.estimator, result.params)
        np.testing.assert_allclose(result.variance, v0, rtol=.03)
    # The GLS optimum cannot be worse than the OLS point under the same noise model.
    assert gls.loglik >= gls.extra["history"][0]["loglik_ols_estimate"] - 1e-6
    assert noise.components["ar_method"].eq("kalman_ml").sum() >= 10
    assert np.isfinite(list(gls.se.values())).all()


def test_iterated_gls_refits_noise_from_gls_residuals():
    panel, group, v0 = synthetic(SV_TRUE, n_days=8, trades=2, seed=4)
    result, noise = fit_gls(panel, group, "SV", iterations=2, common_correlation=False)
    history = result.extra["history"]
    assert [row["step"] for row in history] == [1, 2] and result.success
    assert noise.correlation == 0 and history[1]["common_correlation"] == 0
    assert _errors(result.params).max() < .15
    np.testing.assert_allclose(result.variance, v0, rtol=.05)


def test_weighted_panel_with_unit_weights_matches_prepared_panel():
    from src.estimate_alternatives import _WeightedPanel
    panel, _, _ = synthetic(SV_TRUE, n_days=4, trades=2)
    base, weighted = _PreparedPanel(panel), _WeightedPanel(panel, np.ones(len(panel.day)))
    for name in ("target", "sqrt_weight", "bs_variance"):
        np.testing.assert_allclose(getattr(weighted, name), getattr(base, name), rtol=1e-12, atol=1e-15)
    assert weighted.within_sse == pytest.approx(base.within_sse, rel=1e-12, abs=1e-18)
    assert weighted.scale == base.scale
    with pytest.raises(ValueError):
        _WeightedPanel(panel, np.zeros(len(panel.day)))


def test_estimate_py_is_unchanged_for_provenance_checks():
    """WP2 (run_analysis.verify_simulations), CUDA and R7 checkpoints hash src/estimate.py."""
    import hashlib
    import json
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256((root / "src/estimate.py").read_bytes()).hexdigest()
    checked = False
    manifest = root / "results/btc_20261204/simulations/run_manifest.json"
    if manifest.is_file():
        assert json.loads(manifest.read_text())["code_sha256"]["src/estimate.py"] == digest
        checked = True
    if shutil.which("git"):
        shown = subprocess.run(["git", "-C", str(root), "show", "main:src/estimate.py"], capture_output=True)
        if shown.returncode == 0:
            assert hashlib.sha256(shown.stdout).hexdigest() == digest
            checked = True
    if not checked:
        pytest.skip("neither the WP2 manifest nor git ref main is available")
