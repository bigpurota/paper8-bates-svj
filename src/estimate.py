"""Concentrated nonlinear least squares for a panel of European option trades."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import ndtr, ndtri, roots_legendre

from .pricing import BatesParams, log_characteristic_affine, price as bates_price

_MODELS = {
    "BS": (),
    "DV": ("alpha", "beta"),
    "DVJD": ("alpha", "beta", "lam", "kbar", "delta"),
    "SV": ("alpha", "beta", "sigma_v", "rho"),
    "SVJD": ("alpha", "beta", "sigma_v", "rho", "lam", "kbar", "delta"),
}
_TABLE2_START = {
    "DV": BatesParams(.020, 1.20),
    "DVJD": BatesParams(.007, .98, lam=.76, kbar=.006, delta=.077),
    "SV": BatesParams(.031, 1.30, .284, .045),
    "SVJD": BatesParams(.019, .78, .343, .078, 15.01, -.001, .019),
}
_BOUNDS = {
    "alpha": (1e-5, 24), "beta": (.001, 25), "sigma_v": (.005, 4),
    "rho": (-.995, .995), "lam": (.0001, 60), "kbar": (-.85, 1), "delta": (.003, 1.4),
}
_VARIANCE_BOUNDS = (1e-4, 16.)
_NORMAL_DENSITY_AT_ZERO = 1 / np.sqrt(2 * np.pi)


@dataclass(frozen=True)
class OptionPanel:
    """One array per trade column, in forward units and annual time units.

    Premium is the discounted cash premium divided by the forward. Rows may
    be unsorted; output residuals and fitted prices use the input row order.
    """

    day: np.ndarray
    maturity: np.ndarray
    strike_over_forward: np.ndarray
    rate: np.ndarray
    is_call: np.ndarray
    premium_over_forward: np.ndarray

    def __post_init__(self):
        day = np.array(self.day, dtype="datetime64[D]", copy=True)
        is_call = np.array(self.is_call, copy=True)
        if is_call.dtype.kind != "b":
            raise ValueError("is_call must have boolean dtype")
        columns = {"day": day, "is_call": is_call}
        for name in ("maturity", "strike_over_forward", "rate", "premium_over_forward"):
            columns[name] = np.array(getattr(self, name), dtype=float, copy=True)
        if day.ndim != 1 or not day.size or any(col.shape != day.shape for col in columns.values()):
            raise ValueError("option panel columns must be nonempty 1-D arrays of the same length")
        if (np.isnat(day).any() or any(not np.isfinite(col).all() for col in columns.values())
                or np.any(columns["maturity"] <= 0) or np.any(columns["strike_over_forward"] <= 0)):
            raise ValueError("option panel needs valid dates, positive maturity/strike and finite inputs")
        for name, col in columns.items():
            col.flags.writeable = False
            object.__setattr__(self, name, col)

    def take(self, rows, day=None):
        """Select trade rows, optionally assigning new dates to those rows."""
        return OptionPanel(
            self.day[rows] if day is None else day, self.maturity[rows],
            self.strike_over_forward[rows], self.rate[rows], self.is_call[rows],
            self.premium_over_forward[rows],
        )


@dataclass(frozen=True)
class FitResult:
    model: str
    params: BatesParams
    days: np.ndarray
    variance: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    se: dict[str, float]
    covariance: np.ndarray | None
    sse: float
    loglik: float
    success: bool
    message: str
    nfev: int
    at_bounds: tuple[str, ...]


@dataclass(frozen=True)
class BootstrapResult:
    names: tuple[str, ...]
    estimates: np.ndarray
    success: np.ndarray
    se: dict[str, float]


def _encode(values, names):
    result = []
    for value, name in zip(values, names):
        if name == "rho":
            result.append(ndtri((1 + value) / 2))
        elif name == "kbar":
            result.append(np.log1p(value))
        else:
            result.append(np.log(value))
    return np.array(result)


def _decode(x, names):
    values = np.exp(x)
    for i, name in enumerate(names):
        if name == "rho":
            values[i] = 2 * ndtr(x[i]) - 1
        elif name == "kbar":
            values[i] = np.expm1(x[i])
    return BatesParams(**dict(zip(names, values)))


def _parameter_bounds(names):
    return tuple(_encode(values, names) for values in zip(*(_BOUNDS[name] for name in names)))


def _start(model, scale, start):
    source = _TABLE2_START[model]
    variance_scale = scale / .155**2
    default = {
        "alpha": source.alpha * variance_scale, "beta": source.beta,
        "sigma_v": source.sigma_v * np.sqrt(variance_scale), "rho": source.rho,
        "lam": source.lam, "kbar": source.kbar * np.sqrt(variance_scale),
        "delta": source.delta * np.sqrt(variance_scale),
    }
    if start is not None:
        for name in _MODELS[model]:
            value = getattr(start, name)
            if value or name in ("rho", "kbar"):
                default[name] = value
    names = _MODELS[model]
    return _encode([np.clip(default[name], *_BOUNDS[name]) for name in names], names)


def _black_time_value(strike, log_strike, total_variance):
    sd = np.sqrt(total_variance)
    d1 = -log_strike / sd + .5 * sd
    d2 = d1 - sd
    # OTM side is numerically stable; ITM parity is applied outside.
    sign = np.where(strike >= 1, 1, -1)
    value = sign * (ndtr(sign * d1) - strike * ndtr(sign * d2))
    derivative = _NORMAL_DENSITY_AT_ZERO * np.exp(-.5 * d1**2) / (2 * sd)
    return value, derivative


@lru_cache(maxsize=32)
def _legendre(order):
    return roots_legendre(order)


class _FourierGroup:
    """Common phases for trades in a narrow interval of maturities."""

    def __init__(self, time, strike, state, scale, phase_budget):
        self.state, self.state_row = np.unique(state, return_inverse=True)
        self.strike, self.strike_col = np.unique(strike, return_inverse=True)
        self.log_strike = np.log(self.strike)
        self.scale = scale
        self.phase_budget = phase_budget
        first, last = time[0], time[-1]
        self.upper = max(32., 12 / np.sqrt(first * scale))
        self.sqrt_strike = np.sqrt(self.strike)
        self.cached_rule = {}
        self.dense = len(self.state) * len(self.strike) <= 1.5 * len(strike)
        self.baseline, _ = _black_time_value(strike, np.log(strike), time * scale)
        if first == last:
            self.maturity = np.array([first])
            self.time_weights = None
        else:
            # Interpolate the smooth Fourier integrand at eight Chebyshev
            # points within this day. Trade times themselves stay unrounded.
            # On the synthetic design each maturity is evaluated directly.
            nodes = -np.cos(np.linspace(0, np.pi, 8))
            self.maturity = first + (last - first) * (1 + nodes) / 2
            barycentric = (-1.) ** np.arange(len(nodes))
            barycentric[[0, -1]] *= .5
            gap = (2 * (time - first) / (last - first) - 1)[:, None] - nodes
            exact = np.abs(gap) <= 4e-15
            weights = np.divide(barycentric, gap, out=np.zeros_like(gap), where=~exact)
            exact_rows = exact.any(axis=1)
            weights[exact_rows] = exact[exact_rows]
            self.time_weights = weights / np.sum(weights, axis=1, keepdims=True)

    def _rule(self, level):
        if level not in self.cached_rule:
            breaks = np.r_[0., 4., self.upper * np.exp2(np.arange(level + 1))]
            if self.upper > 128:
                # Resolve the low-frequency jump component even when a short
                # diffusion horizon needs a very high cutoff.
                extra = 16. * np.exp2(np.arange(int(np.ceil(np.log2(self.upper / 16.)))))
                breaks = np.r_[breaks[:2], extra, breaks[2:]]
            frequency, weights = [], []
            for left, right in zip(breaks[:-1], breaks[1:]):
                span = (right - left) * np.max(np.abs(self.log_strike))
                order = max(24, int(18 + .55 * span))
                nodes, base_weights = _legendre(order)
                frequency.append(left + (right - left) / 2 * (nodes + 1))
                weights.append((right - left) / 2 * base_weights)
            u = np.concatenate(frequency)
            w = np.concatenate(weights) / (np.pi * (.25 + u**2))
            # Keep memory bounded for irregular real panels.
            phase = (np.exp(-1j * self.log_strike[:, None] * u)
                     if len(self.strike) * len(u) <= self.phase_budget else None)
            if len(self.cached_rule) >= 2:
                self.cached_rule.pop(next(iter(self.cached_rule)))
            self.cached_rule[level] = u, w, phase
        return self.cached_rule[level]

    def setup(self, params, min_variance):
        level = 0
        for level in range(10):
            upper = self.upper * 2**level
            c, d = log_characteristic_affine(upper * np.array([.8, 1.]) - .5j, self.maturity[0], params)
            if np.max((c + d * min_variance).real) < -23:
                break
        u, weights, phase = self._rule(level)
        c, d = log_characteristic_affine(u - .5j, self.maturity[:, None], params)
        reference = np.exp(-.5 * (.25 + u**2) * self.maturity[:, None] * self.scale)
        return u, weights, phase, c, d, reference

    def evaluate(self, variance, setup, derivative):
        u, weights, phase, c, d, reference = setup
        cf = np.exp(c + variance[self.state, None, None] * d)
        kernel = (reference - cf) * weights
        value = self.baseline + self._project(kernel, u, phase)
        if not derivative:
            return value
        dv = self._project(-cf * d * weights, u, phase)
        return value, dv

    def _project(self, kernel, u, phase):
        if self.dense and phase is not None and self.time_weights is None:
            single = kernel[:, 0]
            full = single.real @ phase.real.T - single.imag @ phase.imag.T
            return self.sqrt_strike[self.strike_col] * full[self.state_row, self.strike_col]
        result = np.empty(len(self.state_row))
        block_size = max(1, 150_000 // (len(u) * len(self.maturity)))
        for first in range(0, len(result), block_size):
            block = slice(first, first + block_size)
            col = self.strike_col[block]
            row_phase = phase[col] if phase is not None else np.exp(-1j * self.log_strike[col, None] * u)
            state = self.state_row[block]
            if self.time_weights is None:
                projected = np.einsum("iu,iu->i", kernel[state, 0], row_phase)
            else:
                row_kernel = np.einsum("itu,it->iu", kernel[state], self.time_weights[block])
                projected = np.einsum("iu,iu->i", row_kernel, row_phase)
            result[block] = self.sqrt_strike[col] * projected.real
        return result


class _PreparedPanel:
    def __init__(self, panel):
        self.panel = panel
        self.days, self.row_day = np.unique(panel.day, return_inverse=True)
        self.ndays = len(self.days)
        self.nquotes = len(panel.day)
        self.discount = np.exp(-panel.rate * panel.maturity)
        self.intrinsic = self.discount * np.maximum(
            0, np.where(panel.is_call, 1 - panel.strike_over_forward, panel.strike_over_forward - 1),
        )
        # For exact duplicates in (day, maturity, strike), all quotes share
        # one undiscounted time value. This compression preserves OLS SSE.
        points = np.column_stack((panel.maturity, self.row_day, panel.strike_over_forward))
        design, self.row_cell = np.unique(points, axis=0, return_inverse=True)
        self.time, state, self.strike = design.T
        self.state = state.astype(int)
        self.log_strike = np.log(self.strike)
        y = panel.premium_over_forward - self.intrinsic
        weight = np.bincount(self.row_cell, weights=self.discount**2)
        self.sqrt_weight = np.sqrt(weight)
        self.target = np.bincount(self.row_cell, weights=self.discount * y) / weight
        self.within_sse = float(np.sum((y - self.discount * self.target[self.row_cell])**2))
        self.bs_variance, _, _ = self.profile(BatesParams(), np.full(self.ndays, .36))
        self.scale = float(np.median(self.bs_variance))
        time_days = 365 * self.time
        # Near expiry a day is too wide for a common interpolation grid.
        bucket = np.where(time_days < 7, np.floor(np.log(time_days / 7) / np.log1p(.05)),
                          np.floor(time_days))
        starts = np.r_[0, np.flatnonzero(np.diff(bucket)) + 1, len(self.time)]
        phase_budget = min(400_000, 3_000_000 // (len(starts) - 1))
        self.groups = []
        for lo, hi in zip(starts[:-1], starts[1:]):
            ix = slice(lo, hi)
            self.groups.append((ix, _FourierGroup(self.time[ix], self.strike[ix], self.state[ix],
                                                   self.scale, phase_budget)))

    def by_day(self, values):
        return np.bincount(self.state, values, minlength=self.ndays)

    def surface(self, params, variance, *, derivative=True, setup=None):
        if params.sigma_v == 0 and params.lam == 0:
            if params.beta == 0:
                decay, intercept = self.time, .5 * self.time**2 * params.alpha
            else:
                decay = -np.expm1(-params.beta * self.time) / params.beta
                intercept = params.alpha * (self.time - decay) / params.beta
            price, dv = _black_time_value(
                self.strike, self.log_strike, decay * variance[self.state] + intercept,
            )
            return (price, dv * decay) if derivative else price
        if setup is None:
            setup = [group.setup(params, np.min(variance[group.state])) for _, group in self.groups]
        price = np.empty_like(self.time)
        if not derivative:
            for (ix, group), frequencies in zip(self.groups, setup):
                price[ix] = group.evaluate(variance, frequencies, False)
            return price
        dv = np.empty_like(self.time)
        for (ix, group), frequencies in zip(self.groups, setup):
            price[ix], dv[ix] = group.evaluate(variance, frequencies, True)
        return price, dv

    def profile(self, params, start):
        low = np.full(self.ndays, _VARIANCE_BOUNDS[0])
        high = np.full(self.ndays, _VARIANCE_BOUNDS[1])
        variance = start.copy()
        # Reuse the same quadrature while the variance iteration stays near
        # its starting range. Always re-evaluate the returned surface.
        setup = None
        if params.sigma_v or params.lam:
            quadrature_floor = np.maximum(low, variance * .65)
            setup = [group.setup(params, np.min(quadrature_floor[group.state])) for _, group in self.groups]
        converged = np.zeros(self.ndays, dtype=bool)
        for _ in range(36):
            if setup is not None and np.any(variance < quadrature_floor):
                quadrature_floor = np.minimum(quadrature_floor, np.maximum(low, variance * .65))
                setup = [group.setup(params, np.min(quadrature_floor[group.state])) for _, group in self.groups]
            price, dv = self.surface(params, variance, setup=setup)
            slope = dv * self.sqrt_weight
            residual = (price - self.target) * self.sqrt_weight
            gradient = self.by_day(slope * residual)
            curvature = self.by_day(slope**2)
            low = np.where(gradient < 0, variance, low)
            high = np.where(gradient > 0, variance, high)
            newton = variance - gradient / np.maximum(curvature, 1e-28)
            step = np.where((newton >= low) & (newton <= high), newton, (low + high) / 2)
            tol = 2e-8 * np.maximum(.01, variance)
            converged |= (curvature > 1e-28) & (np.abs(newton - variance) <= tol)
            converged |= ((variance <= _VARIANCE_BOUNDS[0] + tol) & (gradient > 0)
                          | (variance >= _VARIANCE_BOUNDS[1] - tol) & (gradient < 0))
            if np.all(converged):
                return variance, price, dv
            variance = np.where(converged, variance, step)
        for day in np.flatnonzero(~converged):
            mask = self.state == day
            strike, maturity = self.strike[mask], self.time[mask]
            target, weight = self.target[mask], self.sqrt_weight[mask]

            def sse(value):
                fitted = bates_price(1., strike, maturity, 0., value, params, strike >= 1.)
                error = (fitted - target) * weight
                return error @ error

            candidate = minimize_scalar(sse, bounds=_VARIANCE_BOUNDS, method="bounded",
                                        options={"xatol": 5e-10})
            variance[day] = min((candidate.x, variance[day], *_VARIANCE_BOUNDS), key=sse)
        price, dv = self.surface(params, variance)
        return variance, price, dv

    def raw_fitted(self, price):
        return self.intrinsic + self.discount * price[self.row_cell]


def _structural_derivatives(prepared, x, names, variance):
    derivative = np.empty((len(prepared.time), len(x)))
    for i in range(len(x)):
        step = 1e-5 * max(1, abs(x[i]))
        upper, lower = x.copy(), x.copy()
        upper[i] += step
        lower[i] -= step
        plus = prepared.surface(_decode(upper, names), variance, derivative=False)
        minus = prepared.surface(_decode(lower, names), variance, derivative=False)
        derivative[:, i] = (plus - minus) / (2 * step)
    return derivative


def _project_jacobian(prepared, derivatives, dv, variance):
    jac = derivatives * prepared.sqrt_weight[:, None]
    free = (variance > _VARIANCE_BOUNDS[0] + 1e-8) & (variance < _VARIANCE_BOUNDS[1] - 1e-8)
    slope = dv * prepared.sqrt_weight * free[prepared.state]
    curvature = prepared.by_day(slope**2)
    for column in jac.T:
        cross = prepared.by_day(slope * column)
        loading = np.divide(cross, curvature, out=np.zeros_like(cross), where=curvature > 0)
        column -= slope * loading[prepared.state]
    return jac


def _cluster_covariance(prepared, jacobian, residual, x, names):
    clusters = prepared.ndays
    df = prepared.nquotes - clusters - len(names)
    if clusters < 2 or df <= 0 or np.linalg.matrix_rank(jacobian) < len(names):
        return None
    scores = np.array([prepared.by_day(col * residual) for col in jacobian.T])
    # Use the SVD of X instead of inverting the squared-condition-number X'X.
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    bread = (vt.T / singular**2) @ vt
    influence = bread @ scores
    scaling = clusters * (prepared.nquotes - 1) / ((clusters - 1) * df)
    delta = np.empty(len(names))
    for i, name in enumerate(names):
        if name == "rho":
            delta[i] = 2 * _NORMAL_DENSITY_AT_ZERO * np.exp(-.5 * x[i]**2)
        else:
            delta[i] = np.exp(x[i])
    influence *= delta[:, None]
    return scaling * influence @ influence.T


def _gaussian_loglik(sse, n):
    return -.5 * n * (1 + np.log(2 * np.pi * max(sse / n, np.finfo(float).tiny)))


def fit(panel, model, *, start=None, compute_se=True, max_nfev=150):
    """Fit BS/DV/DVJD/SV/SVJD by profiling one variance per trading day.

    Pass a BatesParams warm start or a sequence of starts. Without one, jump
    models are optimized from the Bates Table 2 start and a rare-jump start.
    Returned SEs are clustered on trading day (CR1), after partialling out
    the fitted daily variances. Treat inference at bounds with care.
    """
    return _fit_prepared(_PreparedPanel(panel), model, start, compute_se, max_nfev)


def _fit_prepared(prepared, model, start, compute_se, max_nfev):
    model = model.upper()
    if model not in _MODELS:
        raise ValueError(f"unknown option model: {model}")
    names = _MODELS[model]
    if not names:
        params = BatesParams()
        variance = prepared.bs_variance
        price = prepared.surface(params, variance, derivative=False)
        success, message, nfev = True, "daily Black variance profile", 0
        bound_names = ()
        covariance = None
    else:
        lower, upper = _parameter_bounds(names)
        starts = [start] if start is None or isinstance(start, BatesParams) else list(start)
        if start is None and "lam" in names:
            typical = _decode(_start(model, prepared.scale, None), names)
            starts.append(BatesParams(typical.alpha, typical.beta, typical.sigma_v, typical.rho,
                                      .55, -.08, .5 * np.sqrt(prepared.scale)))
        if not starts:
            raise ValueError("at least one structural start is required")

        @lru_cache(maxsize=1)
        def evaluate(key):
            return prepared.profile(_decode(np.array(key), names), prepared.bs_variance)

        def objective(x):
            _, price, _ = evaluate(tuple(x))
            return (price - prepared.target) * prepared.sqrt_weight

        def jac(x):
            variance, _, dv = evaluate(tuple(x))
            derivatives = _structural_derivatives(prepared, x, names, variance)
            # The projected Gauss–Newton Jacobian gives the exact gradient
            # of the concentrated SSE at the interior daily optima.
            return _project_jacobian(prepared, derivatives, dv, variance)

        results = [least_squares(
            objective, _start(model, prepared.scale, seed), jac=jac,
            bounds=(lower, upper), x_scale="jac", ftol=2e-8, xtol=2e-7,
            gtol=1e-10, max_nfev=max_nfev,
        ) for seed in starts]
        best = min(results, key=lambda result: result.cost)
        params = _decode(best.x, names)
        variance, price, _ = evaluate(tuple(best.x))
        success, message, nfev = bool(best.success), str(best.message), sum(r.nfev for r in results)
        close = (best.x - lower < 1e-5) | (upper - best.x < 1e-5)
        bound_names = tuple(np.array(names)[close])
        covariance = _cluster_covariance(prepared, best.jac, best.fun, best.x, names) if compute_se else None
    if np.any((variance <= _VARIANCE_BOUNDS[0] + 1e-8) | (variance >= _VARIANCE_BOUNDS[1] - 1e-8)):
        bound_names += ("variance",)
    fitted = prepared.raw_fitted(price)
    residuals = prepared.panel.premium_over_forward - fitted
    sse = float(residuals @ residuals)
    se = dict.fromkeys(names, np.nan) if covariance is None else dict(zip(names, np.sqrt(np.diag(covariance))))
    return FitResult(model, params, prepared.days, variance, fitted, residuals, se, covariance,
                     sse, _gaussian_loglik(sse, prepared.nquotes), success, message, nfev, bound_names)


def wednesday_bootstrap_panels(panel, *, repetitions=200, block_length_weeks=4, seed=20261204):
    """Yield moving-block draws of whole weeks, including gaps in the calendar."""
    days = np.unique(panel.day)
    offsets = (days - days[0]).astype(int)
    if np.any(offsets % 7):
        raise ValueError("trade days must occupy a single weekday for a weekly block bootstrap")
    length = offsets[-1] // 7 + 1
    if not 1 <= block_length_weeks <= length or repetitions < 1:
        raise ValueError("invalid bootstrap length or repetitions")
    by_week = {week: np.flatnonzero(panel.day == day) for week, day in zip(offsets // 7, days)}
    rng = np.random.default_rng(seed)
    nblocks = (length + block_length_weeks - 1) // block_length_weeks
    for _ in range(repetitions):
        while True:
            starts = rng.integers(length - block_length_weeks + 1, size=nblocks)
            sampled = (starts[:, None] + np.arange(block_length_weeks)).ravel()[:length]
            occupied = [(position, by_week[week]) for position, week in enumerate(sampled) if week in by_week]
            if occupied:
                break
        rows = np.concatenate([ix for _, ix in occupied])
        assigned = np.concatenate([np.repeat(days[0] + np.timedelta64(7 * pos, "D"), len(ix))
                                   for pos, ix in occupied])
        yield panel.take(rows, day=assigned)


def moving_block_bootstrap(panel, result, *, repetitions=200, block_length_weeks=4, seed=20261204,
                           max_nfev=150):
    """Refit the model on whole-week block draws and return transformed-back SEs."""
    names = _MODELS[result.model]
    values = np.empty((repetitions, len(names)))
    success = np.empty(repetitions, dtype=bool)
    for i, sample in enumerate(wednesday_bootstrap_panels(
        panel, repetitions=repetitions, block_length_weeks=block_length_weeks, seed=seed,
    )):
        estimate = fit(sample, result.model, start=result.params, compute_se=False, max_nfev=max_nfev)
        values[i] = [getattr(estimate.params, name) for name in names]
        success[i] = estimate.success
    se = values[success].std(axis=0, ddof=1) if success.sum() > 1 else np.full(len(names), np.nan)
    return BootstrapResult(names, values, success, dict(zip(names, se)))
