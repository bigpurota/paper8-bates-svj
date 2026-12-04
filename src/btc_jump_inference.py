"""Conditional option-price bootstrap of SV versus SVJD on the BTC panel.

The statistic uses the Gaussian working likelihood of concentrated OLS. Jump
labels are unidentified at zero intensity. Each profile point has its own
plug-in bootstrap calibration. These are conditional, pointwise tests with a
fitted error model, so they do not establish uniform coverage over nuisance
parameters. The joint SVC versus SVJDC test is implemented in joint_fit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import fcntl
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.stats import binomtest
import yaml

from .estimate import (
    OptionPanel, _BOUNDS, _MODELS, _PreparedPanel, _decode, _encode,
    _fit_prepared, _gaussian_loglik, _parameter_bounds, _project_jacobian,
)
from .fit_progress import fit_row, write_fit_progress
from .pricing import BatesParams, jump_variance

# Dense near zero and at the edge where diffusion accounts for little variance.
SHARE_GRID = (0., .01, .025, .05, .1, .2, .35, .5, .65, .8, .9, .95, .975, .99, .999)
MIN_COMPLETION = .90
LR_TOLERANCE = 1e-8
_FREE_NAMES = _MODELS["SVJD"]
_PROFILE_NAMES = tuple(name for name in _FREE_NAMES if name != "lam")
_MAX_LAM = _BOUNDS["lam"][1]
_MAX_GRID_SHARE = 1 / (1 + _BOUNDS["alpha"][0] / (_BOUNDS["beta"][1] * _MAX_LAM * _BOUNDS["delta"][0]**2))


class InferenceUnavailable(ValueError):
    """A valid panel has too little support or could not be fit reliably."""


def jump_share(params):
    vjump = jump_variance(params)
    return float(vjump / (vjump + params.alpha / params.beta))


@dataclass(frozen=True)
class QuoteNoise:
    groups: np.ndarray
    row_group: np.ndarray
    row_week: np.ndarray
    trade_variance: np.ndarray
    shock_variance: np.ndarray
    ar1: np.ndarray
    innovation_correlation: np.ndarray
    cells: pd.DataFrame
    components: pd.DataFrame
    correlations: pd.DataFrame

    def draw(self, rng):
        scale = np.sqrt(self.shock_variance)
        innovation = self.innovation_correlation
        factor = np.sqrt(1 - self.ar1**2)
        stationary = innovation * np.outer(factor, factor) / (1 - np.outer(self.ar1, self.ar1))
        n_weeks = int(self.row_week.max()) + 1
        shocks = np.empty((n_weeks, len(self.groups)))
        shocks[0] = rng.multivariate_normal(np.zeros(len(self.groups)), stationary)
        innovations = rng.multivariate_normal(np.zeros(len(self.groups)), innovation, size=n_weeks - 1)
        for t in range(1, n_weeks):
            shocks[t] = self.ar1 * shocks[t - 1] + factor * innovations[t - 1]
        return (scale[self.row_group] * shocks[self.row_week, self.row_group]
                + np.sqrt(self.trade_variance[self.row_group]) * rng.standard_normal(len(self.row_week)))


def _group_ar(weeks, means, measurement_var):
    """Fit a stationary weekly AR(1) from unevenly sampled noisy cell means."""
    centered = means - means.mean()
    scale = max(float(np.mean(centered**2)), float(measurement_var.mean()), 1e-24)
    moments = float(max(0., centered.var(ddof=1) - measurement_var.mean())) if len(means) > 1 else 0.
    if len(means) < 5:
        return moments, 0., "sparse_independent_weeks"
    y = means / np.sqrt(scale)
    noise = np.maximum(measurement_var / scale, 1e-12)
    gaps = np.diff(weeks, prepend=weeks[0])

    def likelihood(shock_var, phi):
        # Apply the same Kalman whitening to the observations and intercept.
        # The latter is then fit by exact weighted least squares.
        state = np.zeros(2)
        var = shock_var
        innovations = np.empty((len(y), 2))
        logdet = 0.
        for t, (gap, obs_var, value) in enumerate(zip(gaps, noise, y)):
            decay = phi**gap
            state *= decay
            var = decay**2 * var + (1 - decay**2) * shock_var
            total = var + obs_var
            error = np.array([value, 1.]) - state
            innovations[t] = error / np.sqrt(total)
            state += (var / total) * error
            var *= obs_var / total
            logdet += np.log(total)
        data, intercept = innovations.T
        residual = data - intercept * ((data @ intercept) / (intercept @ intercept))
        return .5 * (residual @ residual + logdet)

    candidates = [
        minimize(lambda x: likelihood(np.exp(x[0]), x[1]),
                 [np.log(max(moments / scale, .05)), phi], method="L-BFGS-B",
                 bounds=[(-20., 8.), (-.98, .98)])
        for phi in (0., .6, -.6)
    ]
    good = [fit for fit in candidates if fit.success and np.isfinite(fit.fun)]
    if not good:
        return moments, 0., "moment_fallback"
    best = min(good, key=lambda fit: fit.fun)
    if likelihood(0., 0.) <= best.fun + 1e-7:
        return 0., 0., "zero_shock_boundary"
    return float(np.exp(best.x[0]) * scale), float(best.x[1]), "kalman_ml"


def fit_quote_noise(panel, group_id, residuals):
    """Estimate trade noise and correlated group shocks on the observed cells."""
    group_id = np.asarray(group_id)
    residuals = np.asarray(residuals, dtype=float)
    if (group_id.shape != panel.day.shape or residuals.shape != panel.day.shape
            or np.any(pd.isna(group_id)) or not np.isfinite(residuals).all()):
        raise ValueError("quote noise needs one finite residual and one group per trade")
    day_offset = (panel.day - panel.day.min()).astype(int)
    if np.any(day_offset % 7):
        raise ValueError("quote dates must lie on the same weekly calendar")
    row_week = day_offset // 7
    groups, row_group = np.unique(group_id, return_inverse=True)
    records = pd.DataFrame(dict(week=row_week, group=row_group, residual=residuals))
    grouped = records.groupby(["group", "week"], sort=True)["residual"]
    cells = grouped.agg(n="size", mean="mean", within_variance="var").reset_index()
    cells["within_df"] = cells["n"] - 1
    cells["within_ss"] = cells["within_variance"].fillna(0.) * cells["within_df"]
    within_df = cells["within_df"].sum()
    if within_df == 0:
        raise InferenceUnavailable("trade noise and common group shocks require a multi-trade group/week cell")
    pooled_within = cells["within_ss"].sum() / within_df
    noise_rows = []
    means = np.full((row_week.max() + 1, len(groups)), np.nan)
    for idx, part in cells.groupby("group", sort=True):
        df = int(part["within_df"].sum())
        trade_var = part["within_ss"].sum() / df if df else pooled_within
        shock_var, ar1, method = _group_ar(part["week"].to_numpy(), part["mean"].to_numpy(),
                                          trade_var / part["n"].to_numpy())
        means[part["week"], idx] = part["mean"] - part["mean"].mean()
        noise_rows.append(dict(group_id=groups[idx], n_cells=len(part), n_trades=int(part["n"].sum()),
                               within_df=df, trade_variance=trade_var, pooled_trade_variance=df == 0,
                               shock_variance=shock_var, ar1=ar1,
                               innovation_variance=shock_var * (1 - ar1**2),
                               mean_residual=float(part["mean"].mean()), ar_method=method))
    components = pd.DataFrame(noise_rows)
    trade_var = components["trade_variance"].to_numpy()
    shock_var = components["shock_variance"].to_numpy()
    ar1 = components["ar1"].to_numpy()
    factor = np.sqrt(1 - ar1**2)
    correlation = np.eye(len(groups))
    pairs = []
    for i, group in enumerate(groups):
        for j in range(i):
            both = np.isfinite(means[:, i]) & np.isfinite(means[:, j])
            n = int(both.sum())
            sd = np.sqrt(shock_var[i] * shock_var[j])
            raw = np.nan
            if n >= 3 and sd > 0:
                x, y = means[both][:, [i, j]].T
                covariance = ((x - x.mean()) @ (y - y.mean())) / (n - 1)
                raw = covariance * (1 - ar1[i] * ar1[j]) / (sd * factor[i] * factor[j])
                correlation[i, j] = correlation[j, i] = np.clip(raw, -1., 1.) * n / (n + 20)
            pairs.append(dict(group_id=group, other_group_id=groups[j], weeks_in_common=n,
                              raw_innovation_correlation=raw, i=i, j=j))
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    correlation = (eigenvectors * np.maximum(eigenvalues, 1e-8)) @ eigenvectors.T
    std = np.sqrt(correlation.diagonal())
    correlation /= np.outer(std, std)
    for pair in pairs:
        pair["innovation_correlation"] = correlation[pair.pop("i"), pair.pop("j")]
    correlation_table = pd.DataFrame(pairs, columns=(
        "group_id", "other_group_id", "weeks_in_common", "raw_innovation_correlation", "innovation_correlation",
    ))
    cells["date"] = panel.day.min() + cells["week"].to_numpy() * np.timedelta64(7, "D")
    cells["group_id"] = groups[cells.pop("group").to_numpy()]
    return QuoteNoise(groups, row_group, row_week, trade_var, shock_var, ar1, correlation,
                      cells, components, correlation_table)


@dataclass(frozen=True)
class _Fit:
    params: BatesParams
    variance: np.ndarray
    fitted: np.ndarray
    loglik: float
    success: bool
    nfev: int


def _fit_at_zero(prepared, seed, max_nfev):
    fit = _fit_prepared(prepared, "SV", seed, False, max_nfev)
    return _Fit(fit.params, fit.variance, fit.fitted, fit.loglik, fit.success, fit.nfev)


def _jump_shape(params):
    return jump_variance(replace(params, lam=1.))


def _coordinates(share):
    if share is None:
        lower, upper = _parameter_bounds(_FREE_NAMES)
        lower[4], upper[4] = 0., np.log1p(_MAX_LAM)

        def encode(params):
            x = _encode([1. if name == "lam" else getattr(params, name)
                         for name in _FREE_NAMES], _FREE_NAMES)
            x[4] = np.log1p(params.lam)
            return np.clip(x, lower, upper)

        def decode(x):
            return replace(_decode(x, _FREE_NAMES), lam=np.expm1(x[4]))

        return lower, upper, encode, decode

    # Select beta and alpha from their feasible conditional ranges. Then
    # lambda follows algebraically, with every original bound satisfied.
    ratio = share / (1 - share)
    alpha_min, alpha_max = _BOUNDS["alpha"]
    beta_min, beta_max = _BOUNDS["beta"]
    lower, upper = _parameter_bounds(_PROFILE_NAMES)
    lower[:2], upper[:2] = 0., 1.

    def beta_floor(shape):
        return max(beta_min, alpha_min * ratio / (_MAX_LAM * shape))

    def alpha_ceiling(beta, shape):
        return max(alpha_min, min(alpha_max, beta * _MAX_LAM * shape / ratio))

    def encode(params):
        shape = _jump_shape(params)
        beta_lo = np.log(beta_floor(shape))
        beta_fraction = (np.log(params.beta) - beta_lo) / (np.log(beta_max) - beta_lo)
        alpha_hi = np.log(alpha_ceiling(params.beta, shape))
        alpha_fraction = (np.log(params.alpha) - np.log(alpha_min)) / max(alpha_hi - np.log(alpha_min), 1e-15)
        x = _encode([getattr(params, name) for name in _PROFILE_NAMES], _PROFILE_NAMES)
        x[:2] = alpha_fraction, beta_fraction
        return np.clip(x, lower, upper)

    def decode(x):
        shape_params = _decode(x, _PROFILE_NAMES)
        shape = _jump_shape(shape_params)
        beta = beta_floor(shape) * (beta_max / beta_floor(shape)) ** x[1]
        alpha = alpha_min * (alpha_ceiling(beta, shape) / alpha_min) ** x[0]
        return replace(shape_params, beta=beta, alpha=alpha, lam=alpha * ratio / (beta * shape))

    return lower, upper, encode, decode


def _fit_jump(prepared, share, starts, nested, max_nfev):
    lower, upper, encode, decode = _coordinates(share)

    @lru_cache(maxsize=1)
    def evaluate(key):
        return prepared.profile(decode(np.asarray(key)), prepared.bs_variance)

    def objective(x):
        _, price, _ = evaluate(tuple(x))
        return (price - prepared.target) * prepared.sqrt_weight

    def jac(x):
        variance, _, slope = evaluate(tuple(x))
        derivatives = np.empty((len(prepared.time), len(x)))
        for i in range(len(x)):
            step = 1e-5 * max(1., abs(x[i]))
            plus, minus = x.copy(), x.copy()
            plus[i], minus[i] = min(upper[i], x[i] + step), max(lower[i], x[i] - step)
            high = prepared.surface(decode(plus), variance, derivative=False)
            low = prepared.surface(decode(minus), variance, derivative=False)
            derivatives[:, i] = (high - low) / (plus[i] - minus[i])
        return _project_jacobian(prepared, derivatives, slope, variance)

    encoded = np.unique([encode(seed) for seed in starts], axis=0)
    candidates = [
        least_squares(objective, x, jac=jac, bounds=(lower, upper), x_scale="jac",
                      ftol=2e-8, xtol=2e-7, gtol=1e-10, max_nfev=max_nfev)
        for x in encoded
    ]
    nfev = sum(result.nfev for result in candidates)
    best = min(candidates, key=lambda result: result.cost)
    variance, values, _ = evaluate(tuple(best.x))
    fitted = prepared.raw_fitted(values)
    residuals = prepared.panel.premium_over_forward - fitted
    loglik = _gaussian_loglik(float(residuals @ residuals), prepared.nquotes)
    # The explicitly evaluated restricted fit is a feasible candidate in the
    # free model, including lambda=0 where jump labels disappear.
    if nested is not None and nested.success and nested.loglik >= loglik - LR_TOLERANCE:
        return replace(nested, success=any(result.success for result in candidates), nfev=nfev)
    return _Fit(decode(best.x), variance, fitted, loglik, bool(best.success), nfev)


def _jump_starts(params, scale):
    vol = np.sqrt(scale)
    return (replace(params, lam=.55, kbar=-.08, delta=np.clip(.5 * vol, *_BOUNDS["delta"])),
            replace(params, lam=15., kbar=-.002, delta=np.clip(.12 * vol, *_BOUNDS["delta"])))


def _sum_lr(restricted, free):
    if restricted.success and free.success:
        return max(0., 2 * (free.loglik - restricted.loglik))
    return np.nan


def simulate_quotes(panel, fitted, noise, rng):
    """Replace premiums only. Dates, missing cells and contract rows stay fixed."""
    return replace(panel, premium_over_forward=fitted + noise.draw(rng))


def _one_draw(panel, share, generator, noise, max_nfev, seed):
    sample = simulate_quotes(panel, generator.fitted, noise, np.random.default_rng(seed))
    prepared = _PreparedPanel(sample)
    if share == 0:
        restricted = _fit_at_zero(prepared, generator.params, max_nfev)
    else:
        rare, _ = _jump_starts(generator.params, prepared.scale)
        restricted = _fit_jump(prepared, share, (generator.params, rare), None, max_nfev)
    rare, dense = _jump_starts(restricted.params, prepared.scale)
    starts = (rare, dense) if share == 0 else (restricted.params, dense)
    free = _fit_jump(prepared, None, starts, restricted, max_nfev)
    valid = restricted.success and free.success
    return dict(lr=_sum_lr(restricted, free), free_share=jump_share(free.params) if valid else np.nan,
                restricted_success=restricted.success, free_success=free.success,
                restricted_nfev=restricted.nfev, free_nfev=free.nfev)


def _init_worker(panel, share, generator, noise, max_nfev):
    global _worker_draw
    _worker_draw = partial(_one_draw, panel, share, generator, noise, max_nfev)


def _work(seed):
    return _worker_draw(seed)


def _bootstrap(panel, share, generator, noise, max_nfev, seeds, jobs):
    args = panel, share, generator, noise, max_nfev
    if jobs == 1:
        rows = [_one_draw(*args, seed) for seed in seeds]
    else:
        with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=args) as pool:
            rows = list(pool.map(_work, seeds))
    return pd.DataFrame(rows).assign(replication=np.arange(1, len(seeds) + 1), share_fixed=share)


def _checkpoint_draws(directory, sha256, panel, share, generator, noise, max_nfev, seeds, jobs):
    filename = directory / f"{share:g}.csv"
    record = filename.with_suffix(".json")
    signature = hashlib.sha256(json.dumps(asdict(generator.params)).encode())
    for array in (generator.fitted, noise.trade_variance, noise.shock_variance,
                  noise.ar1, noise.innovation_correlation):
        signature.update(array.tobytes())
    generation = signature.hexdigest()
    try:
        saved = json.loads(record.read_text(encoding="utf-8"))
        if (saved["generation"] == generation and saved["sha256"] == sha256(filename)
                and saved["repetitions"] == len(seeds) and saved["max_nfev"] == max_nfev):
            cached = pd.read_csv(filename)
            return cached, saved["elapsed_seconds"], True
    except (OSError, KeyError, ValueError):
        pass
    start = perf_counter()
    draws = _bootstrap(panel, share, generator, noise, max_nfev, seeds, jobs)
    elapsed = perf_counter() - start
    temporary = filename.with_suffix(".tmp")
    draws.to_csv(temporary, index=False)
    temporary.replace(filename)
    temporary.write_text(json.dumps(dict(generation=generation, sha256=sha256(filename), repetitions=len(seeds),
                                         max_nfev=max_nfev, elapsed_seconds=elapsed)), encoding="utf-8")
    temporary.replace(record)
    return draws, elapsed, False


def _calibrate(lr, draws, alpha):
    draws = np.asarray(draws, dtype=float)
    valid = np.sort(draws[np.isfinite(draws)])
    above = int(np.count_nonzero(valid >= lr - LR_TOLERANCE))
    total, failed = len(draws), len(draws) - len(valid)
    result = dict(lr=lr, bootstrap_requested=total, bootstrap_completed=len(valid),
                  exceedances=above, p_value=None, critical_lr=None, mc_p_lower=None, mc_p_upper=None,
                  minimum_p_value=(1 + failed) / (1 + total),
                  rejects=None, status="insufficient_converged_draws")
    if len(valid) < np.ceil(MIN_COMPLETION * total):
        return result
    rank = int(np.ceil(alpha * (total + 1))) - 1
    # Failed draws count as exceedances. Critical values and p-values apply
    # the same upper-tail order statistic, including ties and the plus-one.
    if rank > failed:
        result["critical_lr"] = float(valid[-(rank - failed)])
    p = (1 + above + failed) / (total + 1)
    result.update(p_value=p, rejects=p < alpha, status="ok",
                  mc_p_lower=binomtest(above, total).proportion_ci().low,
                  mc_p_upper=binomtest(above + failed, total).proportion_ci().high)
    return result


def _grid_interval(rows):
    """Report contiguous accepted runs on the computed grid and endpoint brackets."""
    regions = []
    for i, row in enumerate(rows):
        if row["rejects"] is not False:
            continue
        q = row["share_fixed"]
        if i and rows[i - 1]["rejects"] is False:
            regions[-1]["last_accepted"] = q
        else:
            regions.append(dict(first_accepted=q, lower_adjacent=rows[i - 1]["share_fixed"] if i else None,
                                lower_adjacent_rejects=rows[i - 1]["rejects"] if i else None))
        next_row = rows[i + 1] if i + 1 < len(rows) else {}
        regions[-1].update(last_accepted=q, upper_adjacent=next_row.get("share_fixed"),
                           upper_adjacent_rejects=next_row.get("rejects"))
    return regions


def _panel_digest(panel, groups):
    digest = hashlib.sha256()
    for array in (panel.day.astype("<M8[D]"), panel.maturity.astype("<f8"),
                  panel.strike_over_forward.astype("<f8"), panel.rate.astype("<f8"),
                  panel.is_call, panel.premium_over_forward.astype("<f8")):
        digest.update(array.tobytes())
    digest.update(pd.util.hash_array(np.asarray(groups)).astype("<u8").tobytes())
    return digest.hexdigest()


def _jump_summary(frame, prepared, free, null, null_draws, alpha, started):
    valid_shares = null_draws["free_share"].dropna()
    summary = {k: null[k] for k in ("lr", "bootstrap_requested", "bootstrap_completed", "exceedances",
                                  "p_value", "critical_lr", "mc_p_lower", "mc_p_upper", "minimum_p_value", "status")}
    summary.update(null_model="SV", alternative_model="SVJD", statistic="twice_gaussian_working_loglik_gain",
                   jump_test_rejects=null["rejects"], alpha=alpha, n_trades=prepared.nquotes,
                   null_bootstrap_seconds=null["bootstrap_seconds"], null_checkpoint_reused=null["checkpoint_reused"],
                   n_wednesdays=prepared.ndays, panel_sha256=_panel_digest(prepared.panel, frame["group_id"]),
                   observed_free_svjd_share=jump_share(free.params), free_svjd_params_diagnostic=asdict(free.params),
                   null_free_share_quantiles={str(p): float(valid_shares.quantile(p)) for p in (.05, .5, .95)}
                   if len(valid_shares) else None,
                   quote_noise="zero-mean additive Gaussian trade and group errors in premium/forward units; "
                               "group-specific trade noise plus correlated weekly group AR(1) shocks; "
                               "pairwise innovation correlations shrunk by n/(n+20) and made positive definite; "
                               "simulated premiums are left unclipped and the panel is never re-filtered",
                   bootstrap_rule="plus-one upper-tail rank p; failed fits count as exceedances, "
                                  "at least 90% must converge; Monte Carlo bounds use Clopper-Pearson",
                   conditional_design="original trades and fitted Wednesday V_t held fixed in generation; "
                                      "all V_t and structural pricing parameters refit in each replicate",
                   elapsed_seconds=perf_counter() - started)
    return summary


def analyze_panel(frame, config, *, profile=True, jobs=1, share_grid=SHARE_GRID, max_nfev=150,
                  progress=None, checkpoint=None, publish_null=None, fit_progress=None):
    """Fit and bootstrap a primary or sensitivity option panel on fixed support.

    Override the grid or optimizer budget for synthetic checks. The CLI uses
    the registered null replication count and prioritizes the null when requested.
    """
    from .run_analysis import option_panel

    start = perf_counter()
    reporting = config["reporting"]
    alpha = float(reporting["jump_test_alpha"])
    repetitions = int(reporting["calibration"]["repetitions"])
    grid = tuple(share_grid)
    if (not grid or grid[0] != 0 or grid != tuple(sorted(set(grid)))
            or not 0 <= grid[-1] < _MAX_GRID_SHARE):
        raise ValueError("the jump-share grid must increase from zero and stay below the coordinate limit")
    if not 0 < alpha < 1 or repetitions < 1 or jobs < 1 or max_nfev < 1:
        raise ValueError("invalid bootstrap settings")
    panel = option_panel(frame, OptionPanel)
    prepared = _PreparedPanel(panel)
    if prepared.ndays < 2 or prepared.nquotes - prepared.ndays <= len(_FREE_NAMES):
        raise InferenceUnavailable("insufficient Wednesday clusters or residual degrees of freedom for SVJD")

    def publish_observed(sv, free=None, *, include_lr=False):
        if fit_progress is None:
            return
        fits = [("SV", sv)]
        if free is not None:
            fits.append(("SVJD", free))
        rows = []
        for model, result in fits:
            residuals = panel.premium_over_forward - result.fitted
            rows.append(fit_row(model, result, residuals @ residuals))
        fit_progress(rows, dates=prepared.days, n_trades=prepared.nquotes,
                     observed_lr=_sum_lr(sv, free) if include_lr else None)

    sv = _fit_at_zero(prepared, None, max_nfev)
    publish_observed(sv)
    if not sv.success:
        raise InferenceUnavailable("observed SV fit did not converge")
    rare, dense = _jump_starts(sv.params, prepared.scale)
    free = _fit_jump(prepared, None, (rare, dense), sv, max_nfev)
    publish_observed(sv, free)
    if not free.success:
        raise InferenceUnavailable("observed SVJD fit did not converge")
    observed = [sv]
    for q in grid[1:]:
        warm = free.params if free.params.lam > 0 else rare
        fit = _fit_jump(prepared, q, (warm, rare), None, max_nfev)
        observed.append(fit)
    best = max((fit for fit in observed if fit.success), key=lambda fit: fit.loglik)
    if best.loglik > free.loglik + LR_TOLERANCE:
        free = _fit_jump(prepared, None, (best.params, free.params), best, max_nfev)
        if not free.success:
            raise InferenceUnavailable("observed SVJD fit did not converge after a profile warm start")
    elif best.loglik > free.loglik:
        free = best
    publish_observed(sv, free, include_lr=True)

    seeds = np.random.SeedSequence([config["seed"], 883]).spawn(repetitions)
    if not profile:
        grid, observed = grid[:1], observed[:1]
    rows, profile_draws, components, correlations, cells, paths = [], [], [], [], [], []
    null_draws = None
    for q, restricted in zip(grid, observed):
        if progress is not None:
            progress(f"q={q:g}, {repetitions} bootstrap panels" if restricted.success
                     else f"q={q:g}, restricted fit failed")
        row = dict(share_fixed=q, fit_success=restricted.success, loglik=restricted.loglik,
                   nfev=restricted.nfev, **asdict(restricted.params),
                   lr=None, p_value=None, rejects=None, status="profile_fit_failed")
        if restricted.success:
            noise = fit_quote_noise(panel, frame["group_id"], panel.premium_over_forward - restricted.fitted)
            args = panel, q, restricted, noise, max_nfev, seeds, jobs
            if checkpoint is None:
                started = perf_counter()
                draws = _bootstrap(*args)
                elapsed, reused = perf_counter() - started, False
            else:
                draws, elapsed, reused = checkpoint(*args)
            row.update(_calibrate(_sum_lr(restricted, free), draws["lr"].to_numpy(), alpha))
            row.update(bootstrap_seconds=elapsed, checkpoint_reused=reused)
            if q == 0:
                null_draws = draws
            else:
                profile_draws.append(draws)
            components.append(noise.components.assign(share_fixed=q))
            correlations.append(noise.correlations.assign(share_fixed=q))
            cells.append(noise.cells.assign(share_fixed=q))
            paths.append(pd.DataFrame(dict(model="fixed_share", share_fixed=q, date=prepared.days,
                                           variance=restricted.variance)))
        rows.append(row)
        if q == 0 and profile and publish_null is not None:
            summary = _jump_summary(frame, prepared, free, row, draws, alpha, start)
            summary.update(profile_requested=True, profile_status="in_progress", profile_grid=list(grid),
                           profile_points_calibrated=int(row["status"] == "ok"))
            publish_null(summary, {"null_draws.csv": draws, "share_profile.csv": pd.DataFrame(rows),
                                   "profile_draws.csv": draws.iloc[:0], "noise_components.csv": components[0],
                                   "noise_correlations.csv": correlations[0], "residual_cells.csv": cells[0],
                                   "variance_paths.csv": paths[0]})
    paths.append(pd.DataFrame(dict(model="free_svjd", share_fixed=np.nan, date=prepared.days,
                                   variance=free.variance)))
    summary = _jump_summary(frame, prepared, free, rows[0], null_draws, alpha, start)
    mle_share = jump_share(free.params)
    # Its LR is identically zero by construction. Include the MLE in the
    # interval even if it falls beyond the tested grid or between grid points.
    interval_rows = rows.copy()
    if profile and all(abs(row["share_fixed"] - mle_share) > 1e-12 for row in rows):
        interval_rows.append(dict(share_fixed=mle_share, rejects=False))
        interval_rows.sort(key=lambda row: row["share_fixed"])
    summary.update(profile_requested=profile, profile_confidence_level=1 - alpha if profile else None,
                   profile_grid=list(grid) if profile else None,
                   profile_status="completed" if profile else "not_requested",
                   profile_points_calibrated=sum(row["status"] == "ok" for row in rows) if profile else None,
                   bootstrap_seconds_total=sum(row.get("bootstrap_seconds", 0.) for row in rows),
                   profile_accepted_grid_regions=_grid_interval(interval_rows) if profile else None,
                   profile_method="pointwise plug-in bootstrap inversion on the supplied grid plus the MLE; "
                                  "endpoints between tested points or outside the grid are unresolved")
    tables = {"null_draws.csv": null_draws,
              "noise_components.csv": pd.concat(components, ignore_index=True),
              "noise_correlations.csv": pd.concat(correlations, ignore_index=True),
              "residual_cells.csv": pd.concat(cells, ignore_index=True),
              "variance_paths.csv": pd.concat(paths, ignore_index=True)}
    if profile:
        tables["share_profile.csv"] = pd.DataFrame(rows)
        tables["profile_draws.csv"] = pd.concat(profile_draws or [null_draws.iloc[:0]], ignore_index=True)
    return summary, tables


def run_market(config_path, analysis_dir, out, *, jobs=1, cache=None, simulations=None, null_only=False):
    from .analysis_panel import load_analysis_panel
    from .historical_design import KNOWN_SIMULATION_DESIGN, historical, market_cache, require_separate_result
    from .pricing_checks import table1_checks
    from .run_analysis import ROOT, sha256, verify_archive, verify_forward_audit, verify_preregistration, verify_simulations

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    calibration = config["reporting"]["calibration"]
    # PyYAML resolves the unquoted key 'null' in the frozen YAML as None.
    if config["sample"]["primary_currency"] != "BTC" or calibration.get("null", calibration.get(None)) != "BTC_fitted_SV":
        raise ValueError("the preregistered primary BTC/SV calibration is required")
    cache = market_cache(ROOT, config, cache)
    historical_run = historical(config)
    inputs = verify_preregistration(config_path, ROOT)
    inputs |= verify_archive(cache, config["sample"], config_path if historical_run else None)
    audit_dir = analysis_dir / "forward_audit"
    inputs |= verify_forward_audit(audit_dir, cache, ROOT, config_path)
    archive_record = json.loads((audit_dir / "manifest.json").read_text(encoding="utf-8")) if historical_run else {}
    simulation_files, _ = verify_simulations(simulations or analysis_dir / "simulations", config, config_path, ROOT)
    inputs |= set(simulation_files) | {ROOT / name for name in (
        "requirements.txt", "src/btc_jump_inference.py", "src/estimate.py", "src/pricing.py", "src/analysis_panel.py",
        "src/run_analysis.py", "src/pricing_checks.py", "src/paper_numbers.yaml", "src/fit_progress.py",
    )}
    cuda_provenance = analysis_dir / "cuda_provenance.json"
    if cuda_provenance.is_file():
        inputs.add(cuda_provenance)
    input_hashes = {path: sha256(path) for path in sorted(inputs)}
    manifest_hashes = {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest
                       for path, digest in input_hashes.items()}
    audit = table1_checks()
    if len(audit) != 25 or not all(row["within_tolerance"] for row in audit):
        raise ValueError("WP1 Table 1 price check did not pass")
    panel = load_analysis_panel(cache, config_path).panel
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock, TemporaryDirectory(prefix=".btc-jump-", dir=out) as stage_dir:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(stage_dir)
        manifest_path = out / "manifest.json"
        require_separate_result(manifest_path, config)
        preliminary = out / "observed_fit_preliminary.json"
        require_separate_result(preliminary, config)
        provenance = {"run_id": analysis_dir.name, "sample_design": config.get("historical", {}).get("design"),
                      "config_sha256": input_hashes[config_path], "input_sha256": manifest_hashes}
        if historical_run:
            provenance.update(archive_status=archive_record["run_status"], archive_coverage=archive_record["archive_coverage"])
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            required_outputs = {"jump_inference.json", "null_draws.csv"}
            accepted_statuses = {"completed", "not_requested", "in_progress"} if null_only else {"completed"}
            if not null_only:
                required_outputs.add("share_profile.csv")
            if (previous["profile_status"] in accepted_statuses and previous["input_sha256"] == manifest_hashes
                    and required_outputs <= previous["outputs"].keys()
                    and all(sha256(out / name) == digest for name, digest in previous["outputs"].items())):
                status = "null calibration" if null_only else "completed profile"
                print(f"BTC jump inference: verified {status}", file=sys.stderr, flush=True)
                return
        except (OSError, KeyError, ValueError):
            pass

        def publish(summary, tables):
            summary.update(currency="BTC", design="primary", calibration_source="observed_btc_panel",
                           config_sha256=input_hashes[config_path])
            if historical_run:
                summary.update(sample_design=config["historical"]["design"], archive_status=archive_record["run_status"],
                               archive_coverage=archive_record["archive_coverage"])
            for name, table in tables.items():
                table.to_csv(stage / name, index=False)
            (stage / "jump_inference.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
            if any(sha256(path) != digest for path, digest in input_hashes.items()):
                raise ValueError("BTC jump-inference inputs changed during fitting; staged outputs were discarded")
            names = (*tables, "jump_inference.json")
            manifest = {
                "run_id": analysis_dir.name,
                "seed": config["seed"],
                "seed_stream": 883,
                "jobs": jobs,
                "profile_status": summary["profile_status"],
                "input_sha256": manifest_hashes,
                "outputs": {name: sha256(stage / name) for name in names},
            }
            if historical_run:
                manifest.update(sample_design=config["historical"]["design"], archive_status=archive_record["run_status"],
                                archive_coverage=archive_record["archive_coverage"], simulation_validation=KNOWN_SIMULATION_DESIGN)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for name in (*names, "manifest.json"):
                (stage / name).replace(out / name)

        key = hashlib.sha256(json.dumps(manifest_hashes, sort_keys=True).encode()).hexdigest()
        directory = out / ".checkpoints" / key
        directory.mkdir(parents=True, exist_ok=True)
        print(f"BTC jump inference: fitting {len(panel):,} trades", file=sys.stderr, flush=True)
        summary, tables = analyze_panel(panel, config, profile=not null_only, jobs=jobs,
                                        progress=lambda message: print(message, file=sys.stderr, flush=True),
                                        checkpoint=partial(_checkpoint_draws, directory, sha256),
                                        publish_null=publish, fit_progress=partial(write_fit_progress, preliminary, provenance))
        publish(summary, tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="normalized Deribit and FRED cache directory")
    parser.add_argument("--simulations-dir", type=Path, help="known-design WP2 simulation results")
    parser.add_argument("--jobs", default=1, type=int)
    parser.add_argument("--null-only", action="store_true", help="Calibrate the null and defer bootstrap intervals for nonzero jump shares")
    args = parser.parse_args(argv)
    try:
        run_market(args.config.resolve(), args.analysis_dir.resolve(), args.out_dir.resolve(), jobs=args.jobs,
                   cache=args.cache, simulations=args.simulations_dir, null_only=args.null_only)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"BTC jump inference: {error}\n")


if __name__ == "__main__":
    main()
