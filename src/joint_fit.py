"""Joint option-panel and variance-path working likelihood for Bates R7–R9.

Options use forward-normalized NL-OLS with a profiled iid Gaussian error
variance. The CIR contribution is the exact conditional density of log V,
including its Jacobian, with the first state conditioned on. The daily log
variances are optimized as incidental parameters. This objective uses the
structure of Bates (1996), Eq. (30), with a different options likelihood from
his group-correlated GLS. Its inference applies to this working error model.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.optimize import minimize
from scipy.special import ive
from scipy.stats import binomtest, chi2

from .estimate import (
    OptionPanel,
    _MODELS,
    _PreparedPanel,
    _VARIANCE_BOUNDS,
    _decode,
    _encode,
    _fit_prepared,
    _gaussian_loglik,
    _parameter_bounds,
    _structural_derivatives,
)
from .pricing import BatesParams, jump_variance
from .vol_timeseries import cir_loglik, fit_cir, simulate_cir


@dataclass(frozen=True)
class JointFit:
    model: str
    params: BatesParams
    alpha_physical: float
    beta_physical: float
    sigma_v_physical: float
    days: np.ndarray
    variance: np.ndarray
    option_loglik: float
    cir_loglik: float
    option_noise_sd: float
    success: bool
    niter: int
    message: str
    at_bounds: tuple[str, ...]

    @property
    def loglik(self):
        return self.option_loglik + self.cir_loglik

    @property
    def sqrt_jump_variance(self):
        return float(np.sqrt(jump_variance(self.params)))

    @property
    def physical_params(self):
        return self.alpha_physical, self.beta_physical, self.sigma_v_physical


@dataclass(frozen=True)
class JointLR:
    statistic: float
    p_value: float
    p_chi2: float
    bootstrap_lr: np.ndarray
    mc_interval: tuple[float, float]

    @property
    def bootstrap_completed(self):
        return int(np.count_nonzero(np.isfinite(self.bootstrap_lr)))

    @property
    def bootstrap_requested(self):
        return self.bootstrap_lr.size


@dataclass(frozen=True)
class JointComparison:
    svc: JointFit
    sv_unrestricted: JointFit
    svjdc: JointFit
    r7: JointLR
    r9: JointLR


def _cir_state_score(params, variance, dt):
    """Score of conditional log-CIR likelihood with respect to the log states."""
    alpha, beta, sigma = params
    decay = np.exp(-beta * dt)
    scale = sigma**2 * -np.expm1(-beta * dt) / (4 * beta)
    q = 2 * alpha / sigma**2 - 1
    y, nc = variance[1:] / scale, decay * variance[:-1] / scale
    root = np.sqrt(y * nc)
    correction = np.zeros_like(y)
    noncentral = nc >= 1e-14
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        x = root[noncentral]
        correction[noncentral] = x * ive(q + 1, x) / ive(q, x)
    score = np.r_[np.where(noncentral, .5 * (correction - nc), 0.), 0.]
    score[1:] += 1 + q + .5 * (correction - y)
    return score


class _JointObjective:
    """Structural coordinates plus one bounded log variance per trading day."""

    def __init__(self, prepared, dt, model):
        self.prepared = prepared
        self.dt = dt
        self.model = model
        self.names = _MODELS["SVJD" if model == "SVJDC" else "SV"]
        n_options = len(self.names)
        self.free_ts = model == "SV_unrestricted"
        self.cir_indices = [n_options + 1, n_options, n_options + 2] if self.free_ts else [0, n_options, 2]
        self.n_structural = n_options + (3 if self.free_ts else 1)

        lo, hi = _parameter_bounds(self.names)
        scale = np.array([.15, .15, .12, .10, .45, .30, .30])[:n_options]
        if model == "SVJDC":
            # log1p intensity includes the exact null and has a nonzero
            # derivative there, unlike a log or a squared transformation.
            lo[4], hi[4] = 0., np.log1p(np.exp(hi[4]))
        lo, hi = np.r_[lo, np.log(.001)], np.r_[hi, np.log(100.)]
        scale = np.r_[scale, .45]
        if self.free_ts:
            lo, hi = np.r_[lo, np.log([1e-5, .005])], np.r_[hi, np.log([24., 4.])]
            scale = np.r_[scale, .45, .25]

        self.labels = (*self.names, "beta_physical")
        if self.free_ts:
            self.labels += ("alpha_physical", "sigma_v_physical")
        self.lower = np.r_[lo, np.full(prepared.ndays, np.log(_VARIANCE_BOUNDS[0]))]
        self.upper = np.r_[hi, np.full(prepared.ndays, np.log(_VARIANCE_BOUNDS[1]))]
        self.scale = np.r_[scale, np.full(prepared.ndays, .025)]

    def encode(self, params, physical, variance):
        option_values = [getattr(params, name) for name in self.names]
        if self.model == "SVJDC":
            option_values[4] = 1 + params.lam
        option_coordinates = _encode(option_values, self.names)
        ts_coordinates = np.log(physical)[[1, 0, 2] if self.free_ts else [1]]
        return np.clip(np.r_[option_coordinates, ts_coordinates, np.log(variance)], self.lower, self.upper)

    def option_params(self, x):
        if self.model != "SVJDC":
            return _decode(x[:4], self.names)
        diffusion = _decode(x[:4], _MODELS["SV"])
        lam, kbar, delta = np.expm1(x[4]), np.expm1(x[5]), np.exp(x[6])
        return BatesParams(diffusion.alpha, diffusion.beta, diffusion.sigma_v, diffusion.rho, lam, kbar, delta)

    def components(self, x, *, derivative=False):
        variance = np.exp(x[self.n_structural:])
        physical = np.exp(x[self.cir_indices])
        ll_cir = cir_loglik(physical, variance, self.dt)
        if not np.isfinite(ll_cir):
            raise FloatingPointError("nonfinite log-CIR likelihood")
        surface = self.prepared.surface(self.option_params(x), variance, derivative=derivative)
        if derivative:
            fitted, vega = surface
        else:
            fitted, vega = surface, None
        error = (fitted - self.prepared.target) * self.prepared.sqrt_weight
        sse = error @ error + self.prepared.within_sse
        if not np.isfinite(sse) or sse <= np.finfo(float).tiny:
            raise FloatingPointError("nonpositive or nonfinite profiled option variance")
        ll_options = _gaussian_loglik(sse, self.prepared.nquotes)
        return ll_options, ll_cir, sse, error, vega

    def value_and_score(self, x):
        options, series, sse, error, vega = self.components(x, derivative=True)
        variance = np.exp(x[self.n_structural:])
        physical = np.exp(x[self.cir_indices])
        weight_error = error * self.prepared.sqrt_weight
        multiplier = self.prepared.nquotes / sse
        score = np.zeros_like(x)
        score[self.n_structural:] = _cir_state_score(physical, variance, self.dt)
        score[self.n_structural:] -= multiplier * self.prepared.by_day(weight_error * vega) * variance
        if self.model == "SVJDC":
            for i, _ in enumerate(self.names):
                high, low = self.perturb(x, i, 1e-5)
                plus = self.prepared.surface(self.option_params(high), variance, derivative=False)
                minus = self.prepared.surface(self.option_params(low), variance, derivative=False)
                width = high[i] - low[i]
                difference = plus - minus
                if i == 4 and low[i] == x[i]:
                    # At the zero-intensity boundary use a second-order
                    # forward derivative and keep all trial rates nonnegative.
                    high[i] += width
                    twice = self.prepared.surface(self.option_params(high), variance, derivative=False)
                    difference = 2 * difference - .5 * (twice - minus)
                score[i] = -multiplier * (weight_error @ difference) / width
        else:
            derivatives = _structural_derivatives(self.prepared, x[:4], self.names, variance)
            score[:4] = -multiplier * (weight_error @ derivatives)
        for i in self.cir_indices:
            high, low = self.perturb(x, i, 2e-5)
            plus = cir_loglik(np.exp(high[self.cir_indices]), variance, self.dt)
            minus = cir_loglik(np.exp(low[self.cir_indices]), variance, self.dt)
            score[i] += (plus - minus) / (high[i] - low[i])
        if not np.isfinite(score).all():
            raise FloatingPointError("nonfinite joint likelihood score")
        return options + series, score

    def perturb(self, x, i, base_step):
        step = base_step * max(1., abs(x[i]))
        high, low = x.copy(), x.copy()
        high[i] = min(self.upper[i], x[i] + step)
        low[i] = max(self.lower[i], x[i] - step)
        return high, low

    def fit(self, starts, maxiter):
        candidates = [self._optimize(initial, maxiter) for initial in starts]
        available = [fit for fit in candidates if np.isfinite(fit.loglik)]
        if not available:
            return candidates[0]
        best = max(available, key=lambda fit: fit.loglik)
        equivalent_converged = [fit for fit in available if fit.success and best.loglik - fit.loglik <= 1e-5]
        return max(equivalent_converged, key=lambda fit: fit.loglik) if equivalent_converged else best

    def _optimize(self, initial, maxiter):
        def loss(z):
            x = np.clip(initial + self.scale * z, self.lower, self.upper)
            try:
                value, score = self.value_and_score(x)
            except ArithmeticError:
                return 1e10 + z @ z, 2 * z
            return -value / self.prepared.ndays, -score * self.scale / self.prepared.ndays

        opt = minimize(
            loss, np.zeros_like(initial), method="L-BFGS-B", jac=True,
            bounds=list(zip((self.lower - initial) / self.scale, (self.upper - initial) / self.scale)),
            options={"maxiter": maxiter, "ftol": 5e-10, "gtol": 5e-5, "maxls": 30, "maxcor": 24},
        )
        x = np.clip(initial + self.scale * opt.x, self.lower, self.upper)
        try:
            options, series, sse, _, _ = self.components(x)
        except ArithmeticError:
            options, series, sse = -np.inf, -np.inf, np.nan
        ok = bool(opt.success and opt.fun < 1e9 and np.isfinite(options + series))
        near = (x - self.lower <= 1e-5) | (self.upper - x <= 1e-5)
        bounds = tuple(name for name, active in zip(self.labels, near) if active)
        if np.any(near[self.n_structural:]):
            bounds += ("variance",)
        return JointFit(
            self.model, self.option_params(x), *map(float, np.exp(x[self.cir_indices])),
            self.prepared.days, np.exp(x[self.n_structural:]), options, series,
            float(np.sqrt(sse / self.prepared.nquotes)), ok, int(opt.nit), str(opt.message), bounds,
        )


def _joint_sv_pair(prepared, option_fit, series_fit, dt, *, maxiter=550):
    """Shared no-jump joint fits for sensitivity analysis and WP2 simulations."""
    params = option_fit.params
    series = (series_fit.alpha, series_fit.beta, series_fit.sigma_v) if series_fit is not None else (params.alpha, params.beta, params.sigma_v)
    restricted = _JointObjective(prepared, dt, "SVC")
    svc = restricted.fit([restricted.encode(params, series, option_fit.variance)], maxiter)
    free = _JointObjective(prepared, dt, "SV_unrestricted")
    nested = free.encode(svc.params, svc.physical_params, svc.variance)
    unrestricted = free.fit([nested], maxiter)
    separate = free.encode(params, series, option_fit.variance)
    try:
        component_options, component_cir, *_ = free.components(separate)
        better_start = component_options + component_cir > unrestricted.loglik + 1e-4
    except ArithmeticError:
        better_start = False
    if not unrestricted.success or better_start:
        unrestricted = free.fit([separate, nested], maxiter)
    return svc, unrestricted


def _joint_svjdc(prepared, dt, svc, svjd_fit, maxiter):
    objective = _JointObjective(prepared, dt, "SVJDC")
    from_null = svc.params
    jump_seed_scale = np.sqrt(np.median(svc.variance))
    # Search two different mark shapes, at the exact null and in its interior.
    nested = BatesParams(from_null.alpha, from_null.beta, from_null.sigma_v, from_null.rho,
                         0., -.05, .6 * jump_seed_scale)
    frequent = BatesParams(from_null.alpha, from_null.beta, from_null.sigma_v, from_null.rho,
                           8., 0., .18 * jump_seed_scale)
    starts = [objective.encode(params, svc.physical_params, svc.variance) for params in (nested, frequent)]
    if svjd_fit is not None:
        starts.append(objective.encode(svjd_fit.params, svc.physical_params, svjd_fit.variance))
    return objective.fit(starts, maxiter)


def _fit_models(prepared, dt, sv_fit, svjd_fit, use_jump_warm_start, maxiter, max_nfev):
    if sv_fit is None:
        sv_fit = _fit_prepared(prepared, "SV", None, False, max_nfev)
    if use_jump_warm_start and svjd_fit is None:
        svjd_fit = _fit_prepared(prepared, "SVJD", None, False, max_nfev)
    try:
        series = fit_cir(sv_fit.variance, dt, compute_se=False)
    except ValueError:
        # A flat option-only initialization does not identify a CIR fit but
        # does not preclude a positive-diffusion joint optimum.
        series = None
    svc, free = _joint_sv_pair(prepared, sv_fit, series, dt, maxiter=maxiter)
    jump = _joint_svjdc(prepared, dt, svc, svjd_fit, maxiter)
    return svc, free, jump


def _lr(null, alternative):
    difference = 2 * (alternative.loglik - null.loglik)
    if not null.success or not alternative.success or not np.isfinite(difference) or difference < -1e-4:
        return np.nan
    return max(0., difference)


def _simulate_under_svc(prepared, dt, svc, seed):
    rng = np.random.default_rng(seed)
    variance = simulate_cir(svc.physical_params, svc.variance[0], dt, rng)
    values = prepared.surface(svc.params, variance, derivative=False)
    premium = prepared.raw_fitted(values) + svc.option_noise_sd * rng.standard_normal(prepared.nquotes)
    source = prepared.panel
    return OptionPanel(source.day, source.maturity, source.strike_over_forward, source.rate, source.is_call, premium)


def _bootstrap_draw(task):
    source, dt, svc, seed, use_jump_warm_start, maxiter, max_nfev = task
    prepared = _PreparedPanel(source)
    try:
        sampled = _simulate_under_svc(prepared, dt, svc, seed)
        null, free, jump = _fit_models(_PreparedPanel(sampled), dt, None, None, use_jump_warm_start, maxiter, max_nfev)
    except ArithmeticError:
        return np.nan, np.nan
    return _lr(null, free), _lr(null, jump)


def _summarize_lr(statistic, draws, *, df=None):
    draws = np.asarray(draws, dtype=float)
    valid = draws[np.isfinite(draws)]
    nominal = float(chi2.sf(statistic, df)) if df is not None else np.nan
    p_value = np.nan
    interval = (np.nan, np.nan)
    if np.isfinite(statistic) and draws.size and valid.size >= ceil(.9 * draws.size):
        above = np.count_nonzero(valid >= statistic - 1e-9)
        missed = draws.size - valid.size
        # Count failed optimizations against rejection. Widen the exact
        # binomial Monte Carlo interval to allow either outcome for failures.
        p_value = (1 + above + missed) / (1 + draws.size)
        lower = binomtest(above, draws.size).proportion_ci().low
        upper = binomtest(above + missed, draws.size).proportion_ci().high
        interval = (lower, upper)
    return JointLR(statistic, p_value, nominal, draws, interval)


def _validate_warm_start(panel, days, fit, model):
    if fit is None:
        return
    if (fit.model != model or not np.array_equal(fit.days, days)
            or np.shape(fit.fitted) != panel.premium_over_forward.shape
            or not np.allclose(fit.fitted + fit.residuals, panel.premium_over_forward, rtol=0., atol=1e-12)):
        raise ValueError(f"Warm-start {model} estimate does not correspond to this option panel")


def joint_comparison(panel, *, year_basis=365, sv_fit=None, svjd_fit=None, bootstrap_repetitions=199,
                     seed=20261204, maxiter=550, max_nfev=150, workers=1):
    """Fit SVC, free joint SV, and SVJDC, and calibrate R7/R9 under SVC.

    Each bootstrap draw samples an exact physical CIR path conditional on the
    first fitted state and independent Gaussian option errors at the original
    trading dates, maturities, strikes and rates. It refits the restricted and
    alternative models. R9 includes exactly zero intensity in the alternative
    search. Both jump-mark parameters are unidentified under its null, so a
    simple 50:50 chi-square mixture is inappropriate. R7 has a nominal chi2(2)
    diagnostic; report the model bootstrap as its primary p-value. Zero draws
    compute only model fits and LR statistics. Pass independent option fits
    for the same panel to reuse warm starts. Supplying an SVJD warm start
    enables the same option-only prefit in each bootstrap replication.
    """
    if not np.isfinite(year_basis) or year_basis <= 0:
        raise ValueError("year_basis must be positive and finite")
    if bootstrap_repetitions < 0 or maxiter < 1 or max_nfev < 1 or workers < 1:
        raise ValueError("Invalid replication count, optimizer budget or worker count")
    prepared = _PreparedPanel(panel)
    if prepared.ndays < 5:
        raise ValueError("Joint fits need at least five distinct trading days")
    dt = np.diff(prepared.days).astype(int) / year_basis
    _validate_warm_start(panel, prepared.days, sv_fit, "SV")
    _validate_warm_start(panel, prepared.days, svjd_fit, "SVJD")
    use_jump_warm_start = svjd_fit is not None
    svc, free, jump = _fit_models(prepared, dt, sv_fit, svjd_fit, use_jump_warm_start, maxiter, max_nfev)
    r7, r9 = _lr(svc, free), _lr(svc, jump)
    draws = np.full((bootstrap_repetitions, 2), np.nan)
    if bootstrap_repetitions and (np.isfinite(r7) or np.isfinite(r9)):
        seeds = np.random.SeedSequence(seed).spawn(bootstrap_repetitions)
        tasks = ((panel, dt, svc, draw_seed, use_jump_warm_start, maxiter, max_nfev) for draw_seed in seeds)
        if workers == 1:
            draws[:] = list(map(_bootstrap_draw, tasks))
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                draws[:] = list(executor.map(_bootstrap_draw, tasks))
    return JointComparison(svc, free, jump, _summarize_lr(r7, draws[:, 0], df=2), _summarize_lr(r9, draws[:, 1]))
