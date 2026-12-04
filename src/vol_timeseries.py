"""Exact CIR transitions. Time is measured in years and V is annualized variance."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import ive
from scipy.stats import chi2


@dataclass(frozen=True)
class CIRFit:
    alpha: float
    beta: float
    sigma_v: float
    loglik: float
    se: dict
    success: bool

    @property
    def half_life_months(self):
        return 12 * np.log(2) / self.beta


def _transition(params, dt):
    alpha, beta, sigma = params
    if not np.all(np.isfinite(params)) or min(params) <= 0:
        raise ValueError("CIR requires positive alpha, beta and sigma_v")
    scale = sigma**2 * -np.expm1(-beta * dt) / (4 * beta)
    return scale, 4 * alpha / sigma**2, np.exp(-beta * dt)


def _intervals(dt, size=None):
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    if size is not None:
        dt = np.broadcast_to(dt, (size,))
    if dt.ndim != 1 or not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("dt must contain positive finite year fractions")
    return dt


def simulate_cir(params, v0, dt, rng):
    """Sample exact transitions for each interval, including v0 in the result."""
    if not np.isfinite(v0) or v0 < 0:
        raise ValueError("Initial variance must be finite and nonnegative")
    dt = _intervals(dt)
    scales, df, persistence = _transition(params, dt)
    values = np.empty(len(dt) + 1)
    values[0] = v0
    for i, (scale, decay) in enumerate(zip(scales, persistence)):
        values[i + 1] = scale * rng.noncentral_chisquare(df, decay * values[i] / scale)
    return values


def cir_loglik(params, values, dt):
    """Conditional log likelihood on log V; the Jacobian is included."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Variance observations must be finite and positive")
    return _loglik(params, values[:-1], values[1:], _intervals(dt, len(values) - 1))


def _loglik(params, before, after, dt):
    scale, df, decay = _transition(params, dt)
    y = after / scale
    nc = decay * before / scale
    logpdf = np.empty_like(y)
    central = nc < 1e-14
    logpdf[central] = chi2.logpdf(y[central], df)
    y1, nc1 = y[~central], nc[~central]
    # Scaled Bessel identity for the noncentral chi-square. Avoid evaluating
    # a Poisson series with millions of terms at small trial volatilities.
    with np.errstate(divide="ignore", invalid="ignore"):
        logpdf[~central] = (-np.log(2) - .5*(np.sqrt(y1)-np.sqrt(nc1))**2
                            + (.25*df-.5)*np.log(y1/nc1)
                            + np.log(ive(.5*df-1, np.sqrt(y1*nc1))))
    return float(np.sum(logpdf + np.log(y)))


def _standard_errors(loss, x):
    # Observed information in log coordinates, transformed to natural units.
    basis = np.eye(3) * 2e-4
    hessian = np.array([[(loss(x+i+j)-loss(x+i-j)-loss(x-i+j)+loss(x-i-j))
                         / (4 * (2e-4)**2) for j in basis] for i in basis])
    if not np.isfinite(hessian).all() or np.linalg.eigvalsh(hessian).min() <= 0:
        return np.full(3, np.nan)
    return np.exp(x) * np.sqrt(np.diag(np.linalg.inv(hessian)))


def fit_cir(values, dt, *, compute_se=True, valid_transitions=None):
    """Fit dV=(alpha-beta*V)dt+sigma_v*sqrt(V)dW to a positive path.

    Gaps are measured by their actual year fractions. The first state is
    conditioned on. valid_transitions can exclude bootstrap block seams.
    SEs use observed information and can be undefined near
    weakly identified optima.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 5 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("At least five finite positive variance observations are required")
    if np.ptp(values) <= 1e-12 * np.max(values):
        raise ValueError("A constant variance path does not identify CIR parameters")
    dt = _intervals(dt, len(values) - 1)
    before, after = values[:-1], values[1:]
    if valid_transitions is not None:
        mask = np.asarray(valid_transitions)
        if mask.dtype != bool or mask.shape != dt.shape or mask.sum() < 4:
            raise ValueError("At least four valid transitions and a Boolean mask per interval are required")
        before, after, dt = before[mask], after[mask], dt[mask]
    mean = (before.mean() + after.mean()) / 2
    # Scale the state to mean one; log-density in log V is invariant to this rescaling.
    before, after = before / mean, after / mean
    increments = after - before
    denom = np.sum((1-before)**2 * dt)
    beta = np.clip(np.dot(1-before, increments) / max(denom, 1e-15), .05, 200)
    sigma = np.sqrt(np.mean((increments - beta*(1-before)*dt)**2 / (before*dt)))
    x0 = np.log([beta, beta, np.clip(sigma, .001, 50)])

    def loss(x):
        ll = _loglik(np.exp(x), before, after, dt)
        return -ll if np.isfinite(ll) else 1e100

    bounds = [(-12, 9), (-12, 9), (-10, 5)]
    opt = minimize(loss, x0, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-13, "gtol": 2e-5, "maxiter": 300})
    if not opt.success:
        retry = minimize(loss, opt.x, method="Nelder-Mead", bounds=bounds,
                         options={"maxiter": 1200, "xatol": 1e-7, "fatol": 1e-8})
        if retry.success and retry.fun <= opt.fun + 1e-7:
            opt = retry
    scales = np.array([mean, 1., np.sqrt(mean)])
    params = np.exp(opt.x) * scales
    errors = _standard_errors(loss, opt.x) * scales if compute_se else [np.nan] * 3
    return CIRFit(*map(float, params), -float(opt.fun),
                  dict(zip(("alpha", "beta", "sigma_v"), errors)), bool(opt.success))
