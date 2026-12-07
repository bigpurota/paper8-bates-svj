"""Registered alternative estimators for the option panel (U3).

Both reuse the Fourier pricing surface and the per-Wednesday spot variances
of `estimate`. They differ only in the loss on the trade residuals
e_i = premium_i/F_i - model_i/F_i.

IV-weighted NL-OLS
    minimize sum_i (e_i / vega_i)^2. vega_i is the Black-76 vega of trade i
    in premium-over-forward units,
        vega_i = exp(-r_i T_i) * sqrt(T_i) * phi(d1_i),
        d1_i = -ln(K_i/F_i) / (s_i sqrt(T_i)) + s_i sqrt(T_i) / 2,
    where s_i is the Black implied volatility (same discounting as the pricer)
    of a reference premium for the same trade. The CLI uses the first-step
    NL-OLS SVJD fitted premium, so a trade's weight does not depend on its own
    pricing error; `reference_premium=None` uses the observed premium (the
    trade's own IV), which correlates the weight with the error and biased
    sigma_v and rho in synthetic panels with large premium noise. The weights
    are fixed before fitting and do not depend on the fitted parameters.
    A first-order expansion gives e_i / vega_i ~ s_i(obs) - s_i(model), so
    the loss is approximately the implied-volatility SSE. vega_i is floored
    at VEGA_FLOOR_FRACTION times the at-the-money vega exp(-rT) sqrt(T) phi(0)
    of the same maturity; a failed inversion uses the panel-median IV.

Feasible NL-GLS (Bates 1996, eqs. 23-26)
    e_it = u_It + sigma_I eta_it, i in group I on Wednesday t;
    u_It = rho_I u_I,t-1 + v_It (one step per calendar week);
    Cov(v_t) = Sigma with Sigma_IJ = r a_I a_J (I != J), Sigma_II = a_I^2.
    Sigma is diagonal plus ONE common innovation correlation r: with 104
    Wednesdays (Bates had 372) a free 40 x 40 Sigma is not estimable.
    Following eq. (25), residuals are split into group-day means and
    within-cell deviations. Deviations contribute sum (e - ebar)^2/sigma_I^2.
    Unlike Bates' conditional approximation (E_{t-1} = rho^n ebar_{t-n}, n <= 4,
    with covariance Sigma + sigma^2/N), the group-day means enter through their
    exact joint Gaussian covariance Omega under the stationary AR(1) model,
    including missing groups and calendar gaps. The log-likelihood is
    therefore the exact Gaussian density of the residual vector under the
    noise model. With no group shocks and equal sigma_I it equals the iid
    Gaussian likelihood of NL-OLS.
    Estimation is two-step (optionally iterated): NL-OLS -> noise model
    from its residuals -> refit (theta, {V_t}) by maximizing the GLS
    likelihood with the noise model fixed. The {V_t} are concentrated out
    jointly by Gauss-Newton because the GLS weights couple Wednesdays.
    Noise model: sigma_I^2 from pooled within-cell variance; (Var u_I, rho_I)
    per group by exact zero-mean Kalman ML on the group's cell means; then r
    by exact joint ML given the group parameters.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.special import ndtr

from .estimate import (
    _MODELS, _NORMAL_DENSITY_AT_ZERO, _VARIANCE_BOUNDS, _PreparedPanel, _black_time_value, _decode,
    _fit_prepared, _gaussian_loglik, _parameter_bounds, _start, _structural_derivatives,
)
from .pricing import BatesParams

VEGA_FLOOR_FRACTION = .01
ESTIMATORS = ("ols", "iv_weighted", "gls")
_LOG_2PI = np.log(2 * np.pi)
_MAX_AR = .98


@dataclass(frozen=True)
class AltFit:
    estimator: str
    model: str
    params: BatesParams
    days: np.ndarray
    variance: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    objective: float
    loglik: float
    se: dict
    se_type: str
    success: bool
    message: str
    nfev: int
    at_bounds: tuple
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# IV-weighted NL-OLS


def black_implied_vol(panel, premium=None):
    """Black-76 implied volatility of each trade under the pricer's convention.

    premium/F = exp(-rT) * Black(K/F, s^2 T); `premium` defaults to the
    observed premium_over_forward. Returns (iv, ok); ok is False when the
    time value is outside the no-arbitrage range.
    """
    discount = np.exp(-panel.rate * panel.maturity)
    k = panel.strike_over_forward
    premium = panel.premium_over_forward if premium is None else np.asarray(premium, dtype=float)
    undiscounted = premium / discount
    intrinsic = np.maximum(0, np.where(panel.is_call, 1 - k, k - 1))
    time_value = undiscounted - intrinsic
    upper = np.minimum(1., k)
    ok = (time_value > 0) & (time_value < upper)
    log_k = np.log(k)
    low = np.full(len(k), -14.)
    high = np.full(len(k), np.log(25.))
    for _ in range(80):
        mid = (low + high) / 2
        value, _ = _black_time_value(k, log_k, np.exp(2 * mid))
        above = value > time_value
        high = np.where(above, mid, high)
        low = np.where(above, low, mid)
    iv = np.exp((low + high) / 2) / np.sqrt(panel.maturity)
    return np.where(ok, iv, np.nan), ok


def iv_vega(panel, reference_premium=None, floor_fraction=VEGA_FLOOR_FRACTION):
    """Black vega in premium-over-forward units.

    Evaluated at the Black implied vol of `reference_premium` (one value per
    trade, e.g. a first-step fitted premium) or, if None, of the observed
    premium itself.
    """
    iv, ok = black_implied_vol(panel, reference_premium)
    fallback = float(np.nanmedian(iv)) if ok.any() else .6
    sigma = np.where(ok, iv, fallback)
    discount = np.exp(-panel.rate * panel.maturity)
    root_t = np.sqrt(panel.maturity)
    sd = sigma * root_t
    d1 = -np.log(panel.strike_over_forward) / sd + sd / 2
    vega = discount * root_t * _NORMAL_DENSITY_AT_ZERO * np.exp(-.5 * d1**2)
    floor = floor_fraction * discount * root_t * _NORMAL_DENSITY_AT_ZERO
    floored = vega < floor
    info = dict(n_trades=int(len(vega)), n_iv_fallback=int((~ok).sum()), fallback_iv=fallback,
                n_vega_floored=int(floored.sum()), floor_fraction=floor_fraction,
                vega_median=float(np.median(vega)), vega_min=float(vega.min()), vega_max=float(vega.max()),
                evaluated_at=("own Black-76 implied volatility of the observed premium" if reference_premium is None
                              else "Black-76 implied volatility of the reference (first-step fitted) premium"))
    return np.maximum(vega, floor), info


def weighted_gaussian_loglik(residuals, weights):
    """Gaussian log-likelihood with Var(e_i) = s^2 / w_i and s^2 at its ML value."""
    n = len(residuals)
    s2 = max(float(weights @ residuals**2) / n, np.finfo(float).tiny)
    return -.5 * n * (1 + np.log(2 * np.pi * s2)) + .5 * float(np.sum(np.log(weights)))


def _jump_rare_start(prepared, model):
    names = _MODELS[model]
    typical = _decode(_start(model, prepared.scale, None), names)
    return BatesParams(typical.alpha, typical.beta, typical.sigma_v, typical.rho, .55, -.08,
                       .5 * np.sqrt(prepared.scale))


def default_starts(prepared, model, warm=None):
    """Warm start (if any) plus the default starts of `estimate.fit`."""
    starts = [] if warm is None else [warm]
    starts.append(None)
    if "lam" in _MODELS[model]:
        starts.append(_jump_rare_start(prepared, model))
    return starts


class _WeightedPanel(_PreparedPanel):
    """`estimate._PreparedPanel` with the loss sum_i w_i (y_i - discount_i * price_cell)^2.

    Kept outside `estimate.py` so that file stays byte-identical to the one
    hashed by the WP2 simulation, CUDA and R7 provenance checks. The
    Fourier quadrature (`scale`, `groups`) is that of the unweighted panel:
    it only selects the integration grid and the default starting values,
    so the weighted fit starts from the same points as NL-OLS. Only the
    per-cell targets, cell weights, within-cell SSE and the Black-Scholes
    variance start are recomputed with the row weights.
    """

    def __init__(self, panel, row_weight):
        super().__init__(panel)
        y = panel.premium_over_forward - self.intrinsic
        w = np.asarray(row_weight, dtype=float)
        if w.shape != y.shape or not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("row weights must be finite, positive and one per trade")
        weight = np.bincount(self.row_cell, weights=w * self.discount**2)
        self.sqrt_weight = np.sqrt(weight)
        self.target = np.bincount(self.row_cell, weights=w * self.discount * y) / weight
        self.within_sse = float(np.sum(w * (y - self.discount * self.target[self.row_cell])**2))
        self.bs_variance, _, _ = self.profile(BatesParams(), np.full(self.ndays, .36))


def fit_weighted(panel, model, weights, *, starts=None, compute_se=True, max_nfev=150,
                 estimator="weighted", prepared=None):
    model = model.upper()
    prepared = prepared or _WeightedPanel(panel, weights)
    if starts is None:
        starts = default_starts(prepared, model)
    result = _fit_prepared(prepared, model, list(starts), compute_se, max_nfev)
    objective = float(weights @ result.residuals**2)
    return AltFit(estimator, model, result.params, result.days, result.variance, result.fitted, result.residuals,
                  objective, weighted_gaussian_loglik(result.residuals, weights), result.se, "cluster_wednesday_weighted",
                  result.success, result.message, result.nfev, result.at_bounds,
                  dict(sse=result.sse, ols_loglik_of_residuals=result.loglik))


def fit_iv_weighted(panel, model, *, reference_premium=None, starts=None, compute_se=True, max_nfev=150,
                    floor_fraction=VEGA_FLOOR_FRACTION):
    vega, info = iv_vega(panel, reference_premium, floor_fraction)
    weights = 1 / vega**2
    fitted = fit_weighted(panel, model, weights, starts=starts, compute_se=compute_se,
                          max_nfev=max_nfev, estimator="iv_weighted")
    rmse_iv = np.sqrt(fitted.objective / len(weights))
    return AltFit(**{**fitted.__dict__, "extra": fitted.extra | dict(vega=info, rmse_iv_approx=float(rmse_iv))})


def ols_fit(panel, model, *, start=None, compute_se=True, max_nfev=150):
    prepared = _PreparedPanel(panel)
    starts = start if start is None or isinstance(start, BatesParams) else list(start)
    result = _fit_prepared(prepared, model.upper(), starts, compute_se, max_nfev)
    return _from_ols(result)


def _from_ols(result, *, se_type="cluster_wednesday", extra=None):
    return AltFit("ols", result.model, result.params, result.days, result.variance, result.fitted, result.residuals,
                  result.sse, result.loglik, result.se, se_type, result.success, result.message, result.nfev,
                  result.at_bounds, extra or {})


def ols_at(prepared, model, params, *, se=None, message="profiled at given parameters"):
    """NL-OLS fit object at fixed structural parameters (variances re-profiled)."""
    # Same evaluation as estimate._fit_prepared at its optimum.
    variance, price, _ = prepared.profile(params, prepared.bs_variance)
    fitted = prepared.raw_fitted(price)
    residuals = prepared.panel.premium_over_forward - fitted
    sse = float(residuals @ residuals)
    names = _MODELS[model]
    return AltFit("ols", model, params, prepared.days, variance, fitted, residuals, sse,
                  _gaussian_loglik(sse, len(residuals)), se or dict.fromkeys(names, np.nan), "published_cluster",
                  True, message, 0, ())


# --------------------------------------------------------------------------
# Noise model for NL-GLS


@dataclass(frozen=True)
class NoiseModel:
    groups: np.ndarray
    trade_variance: np.ndarray     # sigma_I^2
    shock_variance: np.ndarray     # stationary Var(u_I)
    ar1: np.ndarray                # rho_I per week
    correlation: float             # common innovation correlation r
    components: pd.DataFrame

    @classmethod
    def iid(cls, groups, variance):
        groups = np.asarray(groups)
        n = len(groups)
        return cls(groups, np.full(n, float(variance)), np.zeros(n), np.zeros(n), 0.,
                   pd.DataFrame(dict(group_id=groups)))


def _weeks(day):
    offset = (day - day.min()).astype(int)
    if np.any(offset % 7):
        raise ValueError("GLS needs Wednesdays on one weekly calendar")
    return offset // 7


def _cells(day, group_id, groups):
    """Group-day cells sorted by week then group."""
    group_id = np.asarray(group_id)
    row_group = np.searchsorted(groups, group_id)
    if np.any(row_group >= len(groups)) or np.any(groups[np.minimum(row_group, len(groups) - 1)] != group_id):
        raise ValueError("every trade needs a group of the noise model")
    week = _weeks(day)
    key = week * len(groups) + row_group
    cell_key, row_cell = np.unique(key, return_inverse=True)
    return row_group, row_cell, cell_key // len(groups), cell_key % len(groups)


def _ar1_loglik(weeks, y, measurement, q, phi):
    """Exact log-likelihood of y_t = u_t + eps_t, zero-mean stationary AR(1) u."""
    state, var, total_ll, previous = 0., q, 0., weeks[0]
    for week, value, noise in zip(weeks, y, measurement):
        decay = phi ** (week - previous)
        previous = week
        state *= decay
        var = decay**2 * var + (1 - decay**2) * q
        total = var + noise
        error = value - state
        total_ll -= .5 * (_LOG_2PI + np.log(total) + error**2 / total)
        state += var / total * error
        var *= noise / total
    return total_ll


def _fit_group_ar(weeks, means, measurement):
    scale = max(float(np.mean(means**2)), float(np.mean(measurement)), 1e-30)
    y, noise = means / np.sqrt(scale), np.maximum(measurement / scale, 1e-14)
    excess = max(0., float(np.mean(y**2) - np.mean(noise)))
    if len(y) < 5:
        return excess * scale, 0., "sparse_moment"
    zero = _ar1_loglik(weeks, y, noise, 0., 0.)

    def loss(x):
        return -_ar1_loglik(weeks, y, noise, np.exp(x[0]), x[1])

    fits = [minimize(loss, [np.log(max(excess, .05)), phi], method="L-BFGS-B",
                     bounds=[(-25., 8.), (-_MAX_AR, _MAX_AR)]) for phi in (0., .6, -.5)]
    fits = [fit for fit in fits if np.isfinite(fit.fun)]
    if not fits:
        return excess * scale, 0., "moment_fallback"
    best = min(fits, key=lambda fit: fit.fun)
    if -zero <= best.fun + 1e-9:
        return 0., 0., "zero_shock_boundary"
    return float(np.exp(best.x[0]) * scale), float(best.x[1]), "kalman_ml"


def cell_covariance(cell_group, cell_week, cell_count, noise, correlation=None, block=512):
    """Exact covariance of the group-day mean residuals under eq. (23)."""
    r = noise.correlation if correlation is None else correlation
    ar = noise.ar1
    innovation_sd = np.sqrt(noise.shock_variance * (1 - ar**2))
    corr = np.full((len(ar), len(ar)), r)
    np.fill_diagonal(corr, 1.)
    gamma0 = corr * np.outer(innovation_sd, innovation_sd) / (1 - np.outer(ar, ar))
    m = len(cell_group)
    omega = np.empty((m, m))
    col_ar = ar[cell_group]
    for lo in range(0, m, block):
        hi = min(m, lo + block)
        lag = cell_week[lo:hi, None] - cell_week[None, :]
        gap = np.abs(lag)
        decay = np.where(lag >= 0, ar[cell_group[lo:hi]][:, None] ** gap, col_ar[None, :] ** gap)
        omega[lo:hi] = gamma0[cell_group[lo:hi]][:, cell_group] * decay
    omega[np.diag_indices(m)] += noise.trade_variance[cell_group] / cell_count
    return omega


def _mean_loglik(omega, means):
    lower = cholesky(omega, lower=True, check_finite=False)
    white = solve_triangular(lower, means, lower=True, check_finite=False)
    return -.5 * (white @ white + 2 * np.sum(np.log(np.diag(lower))) + len(means) * _LOG_2PI)


def estimate_noise(day, group_id, residuals, *, common_correlation=True):
    """Feasible noise model of eq. (23) from one set of trade residuals."""
    residuals = np.asarray(residuals, dtype=float)
    groups = np.unique(np.asarray(group_id))
    row_group, row_cell, cell_week, cell_group = _cells(np.asarray(day, dtype="datetime64[D]"), group_id, groups)
    count = np.bincount(row_cell)
    means = np.bincount(row_cell, residuals) / count
    within = np.bincount(row_cell, (residuals - means[row_cell])**2)
    group_df = np.bincount(cell_group, count - 1, minlength=len(groups))
    group_ss = np.bincount(cell_group, within, minlength=len(groups))
    if group_df.sum() == 0:
        raise ValueError("GLS trade noise needs at least one group-day cell with two trades")
    pooled = group_ss.sum() / group_df.sum()
    trade_var = np.where(group_df > 0, group_ss / np.maximum(group_df, 1), pooled)
    trade_var = np.maximum(trade_var, 1e-6 * pooled)
    rows, shock, ar = [], np.zeros(len(groups)), np.zeros(len(groups))
    for g in range(len(groups)):
        cells = np.flatnonzero(cell_group == g)
        shock[g], ar[g], method = _fit_group_ar(cell_week[cells], means[cells], trade_var[g] / count[cells])
        rows.append(dict(group_id=groups[g], n_cells=len(cells), n_trades=int(count[cells].sum()),
                         within_df=int(group_df[g]), trade_variance=trade_var[g], pooled_trade_variance=group_df[g] == 0,
                         shock_variance=shock[g], ar1=ar[g], innovation_variance=shock[g] * (1 - ar[g]**2),
                         ar_method=method))
    noise = NoiseModel(groups, trade_var, shock, ar, 0., pd.DataFrame(rows))
    correlation, status = 0., "diagonal"
    if common_correlation and np.count_nonzero(shock) >= 2:
        active = np.count_nonzero(shock)
        lower = max(-1 / (active - 1) + 1e-3, -.5)

        def loss(r):
            return -_mean_loglik(cell_covariance(cell_group, cell_week, count, noise, r), means)

        best = minimize_scalar(loss, bounds=(lower, .98), method="bounded", options={"xatol": 1e-4})
        correlation = float(best.x) if best.fun <= loss(0.) else 0.
        status = "ml_common_correlation"
    components = noise.components.assign(common_correlation=correlation, correlation_method=status)
    return NoiseModel(groups, trade_var, shock, ar, correlation, components)


# --------------------------------------------------------------------------
# NL-GLS


class GLSPanel:
    """Whitening of trade residuals under a fixed noise model (eqs. 24-26)."""

    def __init__(self, prepared, group_id, noise):
        self.prepared = prepared
        panel = prepared.panel
        self.noise = noise
        row_group, self.row_cell, cell_week, cell_group = _cells(panel.day, group_id, noise.groups)
        self.count = np.bincount(self.row_cell).astype(float)
        self.m = len(self.count)
        self.inv_sd = 1 / np.sqrt(noise.trade_variance[row_group])
        cell_day = np.zeros(self.m, dtype=int)
        cell_day[self.row_cell] = prepared.row_day
        if np.any(np.diff(cell_day) < 0):
            raise ValueError("cells must be ordered by Wednesday")
        self.day_start = np.r_[0, np.flatnonzero(np.diff(cell_day)) + 1]
        if len(self.day_start) != prepared.ndays:
            raise ValueError("every Wednesday must have at least one cell")
        omega = cell_covariance(cell_group, cell_week, self.count, noise)
        lower = cholesky(omega, lower=True, check_finite=False)
        self.inv_lower = solve_triangular(lower, np.eye(self.m), lower=True, check_finite=False)
        logdet = 2 * np.sum(np.log(np.diag(lower)))
        cell_trade_var = noise.trade_variance[cell_group]
        self.constant = (-.5 * (logdet + self.m * _LOG_2PI + np.sum(np.log(self.count)))
                         - .5 * np.sum((self.count - 1) * (_LOG_2PI + np.log(cell_trade_var))))
        self.cell_group, self.cell_week = cell_group, cell_week

    def _means(self, values):
        if values.ndim == 1:
            return np.bincount(self.row_cell, values, minlength=self.m) / self.count
        out = np.empty((self.m, values.shape[1]))
        for j in range(values.shape[1]):
            out[:, j] = np.bincount(self.row_cell, values[:, j], minlength=self.m)
        return out / self.count[:, None]

    def whiten(self, values):
        """Within-cell deviations over sigma_I, then whitened cell means."""
        means = self._means(values)
        scale = self.inv_sd if values.ndim == 1 else self.inv_sd[:, None]
        return np.concatenate([(values - means[self.row_cell]) * scale, self.inv_lower @ means])

    def loglik(self, residuals):
        white = self.whiten(residuals)
        return self.constant - .5 * float(white @ white)

    def variance_jacobian(self, prepared, dv):
        """d residual / d V_t, whitened: within part per trade and mean part by day."""
        g = -prepared.discount * dv[prepared.row_cell]
        means = self._means(g)
        within = (g - means[self.row_cell]) * self.inv_sd
        mean_part = np.add.reduceat(self.inv_lower * means[None, :], self.day_start, axis=1)
        return within, mean_part

    def gauss_newton(self, prepared, within, mean_part, residual_white=None, columns=None):
        n = len(within)
        days = prepared.row_day
        h = mean_part.T @ mean_part
        h[np.diag_indices_from(h)] += np.bincount(days, within**2, minlength=prepared.ndays)
        out = [h]
        if residual_white is not None:
            out.append(np.bincount(days, within * residual_white[:n], minlength=prepared.ndays)
                       + mean_part.T @ residual_white[n:])
        if columns is not None:
            cross = np.stack([np.bincount(days, within * col[:n], minlength=prepared.ndays)
                              for col in columns.T], axis=1) + mean_part.T @ columns[n:]
            out.append(cross)
        return out

    def residuals(self, price):
        return self.prepared.panel.premium_over_forward - self.prepared.raw_fitted(price)

    def profile(self, params, start, max_iter=60):
        """Concentrate {V_t} out of the GLS objective by damped Gauss-Newton."""
        prepared = self.prepared
        low, high = _VARIANCE_BOUNDS
        variance = np.clip(np.asarray(start, dtype=float).copy(), low, high)
        setup, floor = None, None

        def refresh(values):
            nonlocal setup, floor
            if params.sigma_v and (floor is None or np.any(values < floor)):
                floor = np.maximum(low, values * .65) if floor is None else np.minimum(floor, np.maximum(low, values * .65))
                setup = [group.setup(params, np.min(floor[group.state])) for _, group in prepared.groups]

        def state(values):
            refresh(values)
            price, dv = prepared.surface(params, values, setup=setup)
            white = self.whiten(self.residuals(price))
            return price, dv, white, float(white @ white)

        price, dv, white, objective = state(variance)
        damping = 0.
        for _ in range(max_iter):
            within, mean_part = self.variance_jacobian(prepared, dv)
            h, g = self.gauss_newton(prepared, within, mean_part, white)
            tol = 2e-8 * np.maximum(.01, variance)
            free = ~(((variance <= low + tol) & (g > 0)) | ((variance >= high - tol) & (g < 0)))
            if not free.any():
                break
            hf = h[np.ix_(free, free)]
            diag = np.diag(hf).copy()
            try:
                step_f = -np.linalg.solve(hf + damping * np.diag(np.maximum(diag, 1e-30)), g[free])
            except np.linalg.LinAlgError:
                damping = max(1e-6, 10 * damping)
                continue
            decrement = -float(g[free] @ step_f)
            step = np.zeros_like(variance)
            step[free] = step_f
            trial = np.clip(variance + step, low, high)
            if np.all(np.abs(trial - variance) <= tol) or decrement <= 1e-13 * (1 + objective):
                break
            t_price, t_dv, t_white, t_obj = state(trial)
            if t_obj <= objective:
                variance, price, dv, white = trial, t_price, t_dv, t_white
                improvement, objective = objective - t_obj, t_obj
                damping = damping / 10 if damping > 1e-8 else 0.
                if improvement <= 1e-13 * (1 + objective):
                    break
            else:
                damping = max(1e-6, 10 * damping)
                if damping > 1e8:
                    break
        price, dv = prepared.surface(params, variance)
        return variance, price, dv

    def projected_jacobian(self, prepared, derivatives, dv, variance):
        """Whitened structural Jacobian with the variance directions partialled out."""
        g = -prepared.discount[:, None] * derivatives[prepared.row_cell]
        columns = self.whiten(g)
        within, mean_part = self.variance_jacobian(prepared, dv)
        h, cross = self.gauss_newton(prepared, within, mean_part, columns=columns)
        free = (variance > _VARIANCE_BOUNDS[0] + 1e-8) & (variance < _VARIANCE_BOUNDS[1] - 1e-8)
        loading = np.zeros_like(cross)
        if free.any():
            loading[free] = np.linalg.lstsq(h[np.ix_(free, free)], cross[free], rcond=None)[0]
        n = len(within)
        columns[:n] -= within[:, None] * loading[prepared.row_day]
        columns[n:] -= mean_part @ loading
        return columns


def _model_covariance(jacobian, x, names):
    if np.linalg.matrix_rank(jacobian) < len(names):
        return None
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    cov = (vt.T / singular**2) @ vt
    delta = np.array([2 * _NORMAL_DENSITY_AT_ZERO * np.exp(-.5 * x[i]**2) if name == "rho" else np.exp(x[i])
                      for i, name in enumerate(names)])
    return cov * np.outer(delta, delta)


def fit_gls_fixed_noise(prepared, gls, model, starts, variance_start, *, compute_se=True, max_nfev=150):
    """Maximize the GLS likelihood over (theta, {V_t}) for one noise model."""
    names = _MODELS[model]
    if not names:
        raise ValueError("GLS is implemented for models with structural parameters")
    lower, upper = _parameter_bounds(names)

    @lru_cache(maxsize=1)
    def evaluate(key):
        params = _decode(np.array(key), names)
        variance, price, dv = gls.profile(params, variance_start)
        residuals = gls.residuals(price)
        return variance, price, dv, residuals, gls.whiten(residuals)

    def objective(x):
        return evaluate(tuple(x))[4]

    def jac(x):
        variance, _, dv, _, _ = evaluate(tuple(x))
        derivatives = _structural_derivatives(prepared, x, names, variance)
        return gls.projected_jacobian(prepared, derivatives, dv, variance)

    results = [least_squares(objective, _start(model, prepared.scale, seed), jac=jac, bounds=(lower, upper),
                             x_scale="jac", ftol=2e-8, xtol=2e-7, gtol=1e-10, max_nfev=max_nfev)
               for seed in starts]
    best = min(results, key=lambda result: result.cost)
    params = _decode(best.x, names)
    variance, price, _, residuals, white = evaluate(tuple(best.x))
    close = (best.x - lower < 1e-5) | (upper - best.x < 1e-5)
    at_bounds = tuple(np.array(names)[close])
    if np.any((variance <= _VARIANCE_BOUNDS[0] + 1e-8) | (variance >= _VARIANCE_BOUNDS[1] - 1e-8)):
        at_bounds += ("variance",)
    covariance = _model_covariance(best.jac, best.x, names) if compute_se else None
    se = dict.fromkeys(names, np.nan) if covariance is None else dict(zip(names, np.sqrt(np.diag(covariance))))
    quad = float(white @ white)
    return AltFit("gls", model, params, prepared.days, variance, prepared.raw_fitted(price), residuals, quad,
                  gls.constant - .5 * quad, se, "gls_model_based", bool(best.success), str(best.message),
                  sum(r.nfev for r in results), at_bounds)


def noise_summary(noise):
    c = noise.components
    return dict(common_correlation=float(noise.correlation), n_groups=int(len(noise.groups)),
                n_groups_with_shocks=int(np.count_nonzero(noise.shock_variance)),
                median_ar1=float(np.median(noise.ar1)),
                shock_share_median=float(np.median(noise.shock_variance / (noise.shock_variance + noise.trade_variance))),
                ar_methods=c["ar_method"].value_counts().to_dict() if "ar_method" in c else {})


def fit_gls(panel, group_id, model, *, ols=None, starts=None, iterations=1, common_correlation=True,
            compute_se=True, max_nfev=150, prepared=None, progress=None):
    """Feasible NL-GLS: OLS -> noise model -> GLS refit, `iterations` times."""
    model = model.upper()
    prepared = prepared or _PreparedPanel(panel)
    if ols is None:
        ols = ols_fit(panel, model, compute_se=False, max_nfev=max_nfev)
    current, history = ols, []
    starts = [ols.params] if starts is None else list(starts)
    for step in range(iterations):
        noise = estimate_noise(panel.day, group_id, current.residuals, common_correlation=common_correlation)
        gls = GLSPanel(prepared, group_id, noise)
        if progress:
            progress(f"GLS {model} step {step + 1}: {gls.m} group-day cells, r={noise.correlation:.3f}")
        result = fit_gls_fixed_noise(prepared, gls, model, starts, ols.variance,
                                     compute_se=compute_se, max_nfev=max_nfev)
        history.append(dict(step=step + 1, loglik=result.loglik, objective=result.objective,
                            loglik_ols_estimate=gls.loglik(ols.residuals), success=result.success,
                            nfev=result.nfev, **noise_summary(noise)))
        current = result
        starts = [result.params]
    extra = dict(noise=noise_summary(noise), noise_components=noise.components.to_dict("records"),
                 history=history, n_cells=gls.m, sse=float(current.residuals @ current.residuals))
    return AltFit(**{**current.__dict__, "extra": extra}), noise
