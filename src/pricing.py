"""European Bates prices and conditional log-price moments.

The variance intercept is alpha in dV = (alpha - beta * V) dt + sigma_v sqrt(V) dW.
Use risk-neutral parameters for pricing and physical parameters for return likelihoods.
Maturities and continuous rates are expressed in years and inverse years.
The affine equations and Fourier inversion follow Bates (1996), (8)–(15), (31)–(35)
and (A6)–(A21).
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, log

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtr, roots_legendre
from scipy.stats import poisson


@dataclass(frozen=True)
class BatesParams:
    """Bates structural parameters. A jump has mean percentage size kbar."""

    alpha: float = 0.0
    beta: float = 0.0
    sigma_v: float = 0.0
    rho: float = 0.0
    lam: float = 0.0
    kbar: float = 0.0
    delta: float = 0.0

    def __post_init__(self):
        values = (self.alpha, self.beta, self.sigma_v, self.rho, self.lam, self.kbar, self.delta)
        if not np.all(np.isfinite(values)):
            raise ValueError("Bates parameters must be finite")
        if min(self.alpha, self.sigma_v, self.lam, self.delta) < 0:
            raise ValueError("alpha, sigma_v, lam, and delta must be nonnegative")
        if abs(self.rho) > 1 or self.kbar <= -1:
            raise ValueError("rho must be in [-1, 1] and kbar must exceed -1")


def restrict_model(params, model):
    """Apply BS, DV, DVJD, SV or SVJD restrictions to structural parameters."""
    match model.upper():
        case "BS":
            return BatesParams()
        case "DV":
            return BatesParams(alpha=params.alpha, beta=params.beta)
        case "DVJD":
            return replace(params, sigma_v=0.0, rho=0.0)
        case "SV":
            return replace(params, lam=0.0, kbar=0.0, delta=0.0)
        case "SVJD":
            return params
        case _:
            raise ValueError(f"Unknown Bates submodel: {model}")


def _jump_log_mean(params):
    return np.log1p(params.kbar) - 0.5 * params.delta**2


def jump_variance(params):
    """Annualized variance of the compound Poisson log jump component."""
    return params.lam * (_jump_log_mean(params)**2 + params.delta**2)


def half_life_months(beta):
    """Variance shock half-life in months, infinite without mean reversion."""
    return 12 * log(2) / beta if beta > 0 else np.inf


def _decay_integral(x):
    """(1 - exp(-x)) / x, continued to x = 0."""
    out = np.ones_like(x)
    return np.divide(-np.expm1(-x), x, out=out, where=x != 0)


def _one_minus_decay_integral(x):
    """1 - (1 - exp(-x)) / x, accurate near zero."""
    small = np.abs(x) < 1e-3
    series = x * (1/2 + x * (-1/6 + x * (1/24 + x * (-1/120 + x / 720))))
    return np.where(small, series, 1 - _decay_integral(x))


def _log1p_remainder(x):
    """x - log(1 + x), accurate near zero."""
    small = np.abs(x) < 1e-3
    series = x**2 * (1/2 + x * (-1/3 + x * (1/4 + x * (-1/5 + x / 6))))
    return np.where(small, series, x - np.log1p(x))


def _average_diffusion_terms(maturity, beta):
    """Coefficients of V0 and alpha in expected average diffusion variance."""
    x = beta * maturity
    weight = _decay_integral(x)
    if beta == 0:
        return weight, 0.5 * maturity
    return weight, _one_minus_decay_integral(x) / beta


def expected_average_variance(maturity, v0, params):
    """Expected average quadratic variation rate, including jumps (Eq. 27)."""
    maturity, v0 = np.broadcast_arrays(np.asarray(maturity, dtype=float), np.asarray(v0, dtype=float))
    _validate_state(maturity, v0)
    weight, immigration = _average_diffusion_terms(maturity, params.beta)
    return v0 * weight + params.alpha * immigration + jump_variance(params)


def _validate_state(maturity, v0):
    if np.any(~np.isfinite(maturity) | (maturity < 0) | ~np.isfinite(v0) | (v0 < 0)):
        raise ValueError("maturity and initial variance must be finite and nonnegative")


def log_characteristic_affine(
    u, maturity, params, *, log_s0=0.0, drift=0.0, variance_drift=-0.5,
):
    """Return (intercept, slope) of the log-CF as an affine function of V0.

    NumPy broadcasting applies to u, maturity, log_s0 and drift. Complex u
    is supported where the corresponding exponential moment exists. The
    coefficient variance_drift is in d log S, and equals c_v - 0.5 in Eq. (31).
    The drift argument is b under Q and c0 + c1 * (r - r*) under P.
    """
    z = 1j * np.asarray(u, dtype=complex)
    maturity = np.asarray(maturity, dtype=float)
    if np.any(~np.isfinite(maturity) | (maturity < 0)):
        raise ValueError("maturity must be finite and nonnegative")
    constant = z * (np.asarray(log_s0) + maturity * np.asarray(drift))
    jump_log_mgf = z * (np.log1p(params.kbar) + 0.5 * params.delta**2 * (z - 1))
    if params.lam:
        constant = constant + params.lam * maturity * (np.expm1(jump_log_mgf) - z * params.kbar)

    source = z * (0.5 * z + variance_drift)
    sigma_sq = params.sigma_v**2
    if sigma_sq == 0:
        weight, immigration = _average_diffusion_terms(maturity, params.beta)
        return constant + params.alpha * source * maturity * immigration, source * maturity * weight

    # A7/A8 with the square root on the decaying branch. The denominator
    # 1 + (beta-rho*sigma_v*z-d)*E/2 is the little Heston trap written
    # without dividing by beta-rho*sigma_v*z+d, which can vanish at u=-i.
    b = params.beta - params.rho * params.sigma_v * z
    d = np.sqrt(b**2 - 2 * sigma_sq * source)
    difference = b - d
    total = b + d
    rationalize = (source != 0) & (total != 0) & (np.abs(total) > np.abs(difference))
    difference = np.divide(2 * sigma_sq * source, total, out=np.array(difference), where=rationalize)
    difference = np.where(source == 0, 0, difference)
    decay_argument = d * maturity
    integrated_decay = maturity * _decay_integral(decay_argument)
    x = 0.5 * difference * integrated_decay
    slope = source * integrated_decay / (1 + x)
    if params.alpha:
        # Rewrite (b - d)*T - 2*log1p(x) to retain small-T and small-sigma accuracy.
        first = difference * maturity * _one_minus_decay_integral(decay_argument)
        constant = constant + (params.alpha / sigma_sq) * (first + 2 * _log1p_remainder(x))
    return constant, slope


def log_characteristic(u, maturity, v0, params, *, log_s0=0.0, drift=0.0, variance_drift=-0.5):
    """Log characteristic function of log(S_T) with broadcast-compatible inputs."""
    v0 = np.asarray(v0, dtype=float)
    if np.any(~np.isfinite(v0) | (v0 < 0)):
        raise ValueError("initial variance must be finite and nonnegative")
    constant, slope = log_characteristic_affine(
        u, maturity, params, log_s0=log_s0, drift=drift, variance_drift=variance_drift,
    )
    return constant + slope * v0


def characteristic(u, maturity, v0, params, *, log_s0=0.0, drift=0.0, variance_drift=-0.5):
    """Characteristic function of log(S_T)."""
    return np.exp(log_characteristic(
        u, maturity, v0, params, log_s0=log_s0, drift=drift, variance_drift=variance_drift,
    ))


def cumulants(maturity, v0, params, *, log_s0=0.0, drift=0.0, variance_drift=-0.5):
    """First four conditional cumulants of log(S_T) along the last axis.

    Differentiate the affine Riccati equations at z = 0. One integration
    gives the coefficients at all requested maturities, avoiding numerical
    differentiation of nearly equal complex function values.
    """
    maturity, v0, log_s0, drift = np.broadcast_arrays(
        np.asarray(maturity, dtype=float), np.asarray(v0, dtype=float), log_s0, drift,
    )
    _validate_state(maturity, v0)
    result = np.zeros(maturity.shape + (4,))
    result[..., 0] = log_s0 + (drift - params.lam * params.kbar) * maturity

    if params.sigma_v == 0:
        weight, immigration = _average_diffusion_terms(maturity, params.beta)
        variance_time = maturity * (v0 * weight + params.alpha * immigration)
        result[..., 0] += variance_drift * variance_time
        result[..., 1] = variance_time
    elif maturity.size and np.any(maturity):
        times, indices = np.unique(maturity, return_inverse=True)
        source = np.array([variance_drift, 0.5, 0.0, 0.0])

        def riccati_coefficients(_time, state):
            d1, d2, d3 = state[:3]
            linear = params.rho * params.sigma_v * np.array([0, d1, d2, d3])
            quadratic = 0.5 * params.sigma_v**2 * np.array([0, d1**2, 2 * d1 * d2, 2 * d1 * d3 + d2**2])
            slope = state[:4]
            return np.r_[source - params.beta * slope + linear + quadratic, params.alpha * slope]

        solution = solve_ivp(
            riccati_coefficients, (0, times[-1]), np.zeros(8), t_eval=times,
            method="DOP853", atol=1e-14, rtol=2e-11,
        )
        if not solution.success:
            raise RuntimeError(f"Cumulant integration failed: {solution.message}")
        indices = indices.reshape(maturity.shape)
        slope = solution.y[:4].T[indices]
        constant = solution.y[4:].T[indices]
        result += (constant + v0[..., None] * slope) * np.array([1, 2, 6, 24])

    if params.lam:
        mean = _jump_log_mean(params)
        variance = params.delta**2
        raw_jump_moments = np.array([
            mean, mean**2 + variance, mean**3 + 3 * mean * variance,
            mean**4 + 6 * mean**2 * variance + 3 * variance**2,
        ])
        result += params.lam * maturity[..., None] * raw_jump_moments
    return result


def _black_values(forward, strike, total_variance):
    """Undiscounted Black call and put with total, rather than annual, variance."""
    sd = np.sqrt(total_variance)
    log_moneyness = np.log(forward) - np.log(strike)
    d1 = np.divide(log_moneyness, sd, out=np.zeros_like(log_moneyness), where=sd > 0) + 0.5 * sd
    d2 = d1 - sd
    call = forward * ndtr(d1) - strike * ndtr(d2)
    put = strike * ndtr(-d2) - forward * ndtr(-d1)
    difference = forward - strike
    return np.where(sd > 0, call, np.maximum(difference, 0)), np.where(sd > 0, put, np.maximum(-difference, 0))


def _jump_only_values(strike, maturity, params):
    """Poisson mixture for the zero-diffusion limit, which has an atom."""
    intensity = maturity * params.lam
    tilted_intensity = intensity * (1 + params.kbar)
    lo = int(min(poisson.ppf(1e-14, intensity), poisson.ppf(1e-14, tilted_intensity)))
    hi = int(max(poisson.isf(1e-14, intensity), poisson.isf(1e-14, tilted_intensity)))
    counts = np.arange(lo, hi + 1)
    probability = poisson.pmf(counts, intensity)[:, None]
    share_probability = poisson.pmf(counts, tilted_intensity)[:, None]
    sd = np.sqrt(counts[:, None]) * params.delta
    log_forward = -intensity * params.kbar + counts[:, None] * np.log1p(params.kbar)
    gap = log_forward - np.log(strike)
    d1 = np.divide(gap, sd, out=np.zeros_like(gap), where=sd > 0) + 0.5 * sd
    d2 = d1 - sd
    share_tail = np.where(sd > 0, ndtr(d1), gap > 0)
    money_tail = np.where(sd > 0, ndtr(d2), gap > 0)
    call = np.sum(share_probability * share_tail - strike * probability * money_tail, axis=0)
    put = np.sum(strike * probability * (1 - money_tail) - share_probability * (1 - share_tail), axis=0)
    return call, put


@lru_cache(maxsize=32)
def _legendre_rule(order):
    nodes, weights = roots_legendre(order)
    return (nodes + 1) / 2, weights / 2


def _frequency_cutoff(maturity, v0, params, diffusion_variance):
    # Use expected variance for the initial scale. Verify decay under both
    # pricing measures because SV can have a much heavier Fourier tail.
    tail = 8 / np.sqrt(diffusion_variance)
    for _ in range(12):
        probes = tail * np.array([0.75, 0.9, 1.0])
        log_tail = log_characteristic(probes[None, :] - 1j * np.arange(2)[:, None], maturity, v0, params)
        if np.max(log_tail.real) < -29:
            return tail
        tail *= 1.6
    raise ArithmeticError("Bates Fourier cutoff did not reach the requested tail accuracy")


def _price_group(strike, maturity, v0, params, order, upper):
    # Values are in forward units. A common rule and CF serve every strike.
    weight, immigration = _average_diffusion_terms(maturity, params.beta)
    diffusion_variance = maturity * (v0 * weight + params.alpha * immigration)
    effective_jumps = params.lam and (params.kbar or params.delta)
    if maturity == 0 or (params.sigma_v == 0 and not effective_jumps):
        return _black_values(1.0, strike, diffusion_variance)
    if diffusion_variance == 0:
        if effective_jumps:
            return _jump_only_values(strike, maturity, params)
        return _black_values(1.0, strike, diffusion_variance)

    log_strike = np.log(strike)
    if upper is None:
        upper = _frequency_cutoff(maturity, v0, params, diffusion_variance)
    if order is None:
        span = np.max(np.abs(log_strike)) + maturity * params.lam * abs(params.kbar)
        order = max(96, ceil(40 + upper * span / 2))
    nodes, weights = _legendre_rule(order)
    frequencies = upper * nodes
    cf = characteristic(frequencies[None, :] - 1j * np.arange(2)[:, None], maturity, v0, params)
    kernel = (cf * (weights / (np.pi * nodes))).T
    # Bound the matrix size for large strike surfaces.
    integral = np.empty((len(strike), 2))
    chunk_size = max(1, 500_000 // order)
    for start in range(0, len(strike), chunk_size):
        rows = slice(start, start + chunk_size)
        phase = np.exp(-1j * log_strike[rows, None] * frequencies)
        integral[rows] = (phase @ kernel).imag
    call = (0.5 + integral[:, 1]) - strike * (0.5 + integral[:, 0])
    put = strike * (0.5 - integral[:, 0]) - (0.5 - integral[:, 1])
    return call, put


def price(forward, strike, maturity, rate, v0, params, is_call=True, *, order=None, upper=None):
    """Price European calls/puts with a fixed Gauss–Legendre rule per (T, V0).

    Inputs broadcast, including a Boolean is_call per option. Use F = S exp(bT)
    to price a spot option with carry b. Prices use the same units as strike
    and forward and include exp(-rate * T). Scalar inputs return a float. Use
    order and upper together to specify the same frequency rule across calls.
    """
    inputs = (forward, strike, maturity, rate, v0)
    forward, strike, maturity, rate, v0, is_call = np.broadcast_arrays(
        *(np.asarray(value, dtype=float) for value in inputs), np.asarray(is_call, dtype=bool),
    )
    _validate_state(maturity, v0)
    if np.any(~np.isfinite(forward) | (forward <= 0) | ~np.isfinite(strike) | (strike <= 0)):
        raise ValueError("forward and strike must be finite and positive")
    if np.any(~np.isfinite(rate)):
        raise ValueError("rate must be finite")
    if order is not None and (not isinstance(order, (int, np.integer)) or order < 2):
        raise ValueError("quadrature order must be an integer of at least two")
    if upper is not None and (not np.isfinite(upper) or upper <= 0):
        raise ValueError("quadrature upper bound must be finite and positive")

    normalized_strike = (strike / forward).ravel()
    call_mask = is_call.ravel()
    value = np.empty(forward.size)
    groups = {}
    for index, state in enumerate(zip(maturity.flat, v0.flat)):
        groups.setdefault(state, []).append(index)
    for (time, initial_variance), indices in groups.items():
        strikes = normalized_strike[indices]
        call, put = _price_group(strikes, time, initial_variance, params, order, upper)
        # Recover ITM options by parity from the OTM prices. A floor at zero
        # removes roundoff when the OTM premium is below quadrature resolution.
        difference = 1 - strikes
        otm = np.maximum(0, np.where(difference <= 0, call, put))
        intrinsic = np.maximum(0, np.where(call_mask[indices], difference, -difference))
        value[indices] = otm + intrinsic
    value = value.reshape(forward.shape) * forward * np.exp(-rate * maturity)
    return value.item() if value.ndim == 0 else value
