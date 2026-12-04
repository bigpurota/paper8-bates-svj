"""Bates Tables 6–7. Returns are log differences and all rates are annualized."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, roots_legendre, xlogy
from scipy.stats import chi2, kurtosis, skew
import yaml


WEEK = 7 / 365
DM_PER_EUR = 1.95583
PAPER_JUMPS = (-0.004, 0.076)


@dataclass(frozen=True)
class ReturnModel:
    alpha: float
    beta: float
    sigma_v: float
    rho: float
    lam: float = 0.0
    kbar: float = 0.0
    delta: float = 0.0
    c0: float = 0.0
    cv: float = 0.0
    cv0: float = 0.0
    cv1: float = 1.0

    def variance(self, predictor):
        return self.cv0 + self.cv1 * np.asarray(predictor, dtype=float)

    def pricing_params(self, *, jumps=True):
        from .pricing import BatesParams

        return BatesParams(self.alpha, self.beta, self.sigma_v, self.rho,
                           self.lam if jumps else 0.0, self.kbar, self.delta)


@lru_cache(maxsize=8)
def _quadrature(nodes):
    points, weights = roots_legendre(nodes)
    return (points + 1) / 2, weights / (2 * np.pi)


def fourier_density(returns, dt, variance, model, *, nodes=192):
    """Invert the physical CF at the requested log returns (Bates 32–35).

    Adapt the cutoff to the decay of the diffusion CF at each variance and
    horizon. The jump characteristic factor has modulus at most one.
    """
    from .pricing import log_characteristic

    returns, dt, variance = np.broadcast_arrays(
        np.asarray(returns, dtype=float), np.asarray(dt, dtype=float),
        np.asarray(variance, dtype=float)
    )
    if not (np.all(np.isfinite(returns)) and np.all(np.isfinite(dt) & (dt > 0))
            and np.all(np.isfinite(variance) & (variance >= 0))):
        raise ValueError("Returns, positive horizons and nonnegative variances must be finite")
    integrated_variance = (model.alpha / model.beta * dt
                           + (variance - model.alpha / model.beta)
                           * -np.expm1(-model.beta * dt) / model.beta)
    if np.any(integrated_variance <= 0):
        raise ValueError("Fourier inversion requires positive integrated variance")

    horizon = dt[..., None]
    v0 = variance[..., None]
    cutoff = 12 / np.sqrt(integrated_variance)
    diffusion = model.pricing_params(jumps=False)
    for _ in range(12):
        log_tail = log_characteristic(cutoff, dt, variance, diffusion,
                                      drift=model.c0, variance_drift=model.cv - 0.5)
        expand = np.real(log_tail) > -32
        if not np.any(expand):
            break
        cutoff = np.where(expand, cutoff * 1.6, cutoff)
    else:
        raise ArithmeticError("Physical characteristic function did not decay")

    points, weights = _quadrature(nodes)
    u = cutoff[..., None] * points
    log_phi = log_characteristic(u, horizon, v0, model.pricing_params(),
                                 drift=model.c0, variance_drift=model.cv - 0.5)
    return cutoff * np.sum(weights * np.real(np.exp(log_phi - 1j * u * returns[..., None])),
                           axis=-1)


def simulate_returns(model, v0, dt, rng, *, steps=32):
    """Simulate one return per initial state and its realized terminal CIR state.

    CIR transitions on the substeps are exact. Trapezoidal integrated variance
    approximates the random time integral, with the correlated stochastic
    integral recovered from the integrated CIR equation.
    """
    v, dt = np.broadcast_arrays(np.asarray(v0, float), np.asarray(dt, float))
    step = dt / steps
    integral = np.zeros_like(v)
    initial = v
    if model.sigma_v == 0:
        terminal = v * np.exp(-model.beta * dt)
        weight = -np.expm1(-model.beta * dt) / model.beta
        terminal += model.alpha * weight
        integral = (model.alpha / model.beta) * dt + (v - model.alpha / model.beta) * weight
        diffusion = np.sqrt(integral) * rng.standard_normal(v.shape)
        v = terminal
    else:
        decay = np.exp(-model.beta * step)
        scale = -model.sigma_v**2 * np.expm1(-model.beta * step) / (4 * model.beta)
        df = 4 * model.alpha / model.sigma_v**2
        for _ in range(steps):
            next_v = scale * rng.noncentral_chisquare(df, decay * v / scale)
            integral += (v + next_v) * step / 2
            v = next_v
        correlated = (v - initial - model.alpha * dt + model.beta * integral) / model.sigma_v
        diffusion = (model.rho * correlated
                     + np.sqrt((1 - model.rho**2) * integral) * rng.standard_normal(v.shape))

    count = rng.poisson(model.lam * dt)
    jump_mean = np.log1p(model.kbar) - model.delta**2 / 2
    jumps = count * jump_mean
    if np.any(count):
        jumps += np.sqrt(count) * model.delta * rng.standard_normal(v.shape)
    returns = ((model.c0 - model.lam * model.kbar) * dt
               + (model.cv - 0.5) * integral + diffusion + jumps)
    return returns, v


def chi_bar_p(lr):
    """Tail of (χ²₀ + χ²₁)/2 for a single identified one-sided parameter."""
    return float(0.5 * chi2.sf(lr, 1)) if lr > 0 else 1.0


def bootstrap_p(observed, simulated):
    simulated = np.asarray(simulated, float)
    if simulated.size == 0 or not np.all(np.isfinite(simulated)):
        raise ValueError("Bootstrap requires finite LR statistics for all replications")
    return float((1 + np.count_nonzero(simulated >= observed - 1e-10)) / (len(simulated) + 1))


@dataclass(frozen=True)
class Fit:
    model: ReturnModel
    loglik: float
    success: bool


def _lr(full, nested):
    lr = 2 * (full.loglik - nested.loglik)
    if lr < -1e-3:
        raise ArithmeticError(f"Unrestricted fit fell below its nested fit by {-lr / 2:.6g}")
    return max(0.0, float(lr))


def fit_conditional(returns, dt, predictor, initial, *, fixed=None, start=None,
                    multistart=False, nodes=192):
    """Conditional MLE with fixed structural α, σᵥ, ρ and optional restrictions."""
    r, dt, proxy = np.broadcast_arrays(returns, dt, predictor)
    if r.ndim != 1 or len(r) < 10 or np.any(proxy <= 0):
        raise ValueError("Conditional MLE requires at least ten positive variance predictors")
    fixed = dict(fixed or {})
    level = float(np.mean(proxy))
    annual_vol = float(max(0.01, np.std(r) / np.sqrt(np.mean(dt))))
    scales = dict(beta=1., c0=annual_vol, cv=1 / annual_vol,
                  cv0=level, cv1=1., lam=1., kbar=annual_vol, delta=annual_vol)
    # Positivity of the variance map is enforced on its entire nonnegative domain.
    limits = dict(beta=(0.005, 75), c0=(-12, 12), cv=(-12, 12), cv0=(0, 12),
                  cv1=(0, 12), lam=(0, 52), kbar=(-0.95 / annual_vol, 2),
                  delta=(0.0001 / annual_vol, 3))
    if fixed.get("lam") == 0:
        fixed.setdefault("kbar", 0.0)
        fixed.setdefault("delta", 0.0)
    names = [name for name in limits if name not in fixed]
    bounds = [limits[name] for name in names]
    start = start or initial

    def make_model(x):
        return replace(initial, **dict(zip(names, x * [scales[name] for name in names])), **fixed)

    def loss(x):
        model = make_model(x)
        v0 = model.variance(proxy)
        if np.any(v0 <= 0):
            return 1e12
        pdf = fourier_density(r, dt, v0, model, nodes=nodes)
        if not np.all(np.isfinite(pdf)):
            return 1e12
        # Reject oscillatory quadrature at off-support trial parameters. The
        # retained optimum is checked separately using twice as many nodes.
        return -float(np.log(np.maximum(pdf, 1e-13)).sum())

    guesses = [start]
    if multistart:
        if fixed.get("lam", 1) != 0:
            jumps = [(-annual_vol * 0.40, annual_vol * 0.15),
                     (annual_vol * 0.40, annual_vol * 0.15),
                     (0.0, annual_vol * 0.55)]
            guesses.extend(replace(start, lam=0.8, kbar=kbar, delta=delta) for kbar, delta in jumps)
        else:
            guesses.append(replace(start, cv0=level * .4, cv1=.6, c0=r.mean() / dt.mean()))
    results = []
    for guess in guesses:
        x = np.array([getattr(guess, name) / scales[name] for name in names])
        x = np.clip(x, *np.asarray(bounds).T)
        opt = minimize(loss, x, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 180, "ftol": 1e-10, "gtol": 2e-5})
        results.append(opt)
    best = min(results, key=lambda opt: opt.fun)
    return Fit(make_model(best.x), -float(best.fun), bool(best.success and best.fun < 1e11))


def _conditional_pair(r, dt, proxy, initial, fixed, alternative, *, nodes, multistart):
    null = fit_conditional(r, dt, proxy, initial, fixed=fixed, nodes=nodes,
                           multistart=multistart)
    alt_start = replace(null.model, lam=max(initial.lam, 0.5), kbar=initial.kbar, delta=initial.delta)
    alt = fit_conditional(r, dt, proxy, initial, fixed=alternative, start=alt_start,
                          nodes=nodes, multistart=multistart)
    if not null.success or not alt.success:
        raise ArithmeticError("At least one Table 6 likelihood optimization failed")
    if alt.loglik < null.loglik and fixed.get("lam") == 0:
        # The null solution itself is a feasible alternative at λ=0.
        alt = Fit(replace(null.model, kbar=alt.model.kbar, delta=alt.model.delta),
                  null.loglik, True)
    return null, alt


def _fit_table6_models(r, dt, proxy, initial, common, nodes):
    null, full = _conditional_pair(r, dt, proxy, initial, common | {"lam": 0.0},
                                   common, nodes=nodes, multistart=True)
    target = common | {"kbar": initial.kbar, "delta": initial.delta}
    fixed_shape = fit_conditional(r, dt, proxy, initial, fixed=target, start=full.model, nodes=nodes)
    if not fixed_shape.success:
        raise ArithmeticError("Table 6 fixed-mark likelihood optimization failed")
    if fixed_shape.loglik < null.loglik:
        fixed_shape = Fit(replace(null.model, kbar=initial.kbar, delta=initial.delta),
                          null.loglik, True)
    constrained_fits = {}
    for hypothesis, fixed in (("delta_equals_options", {"delta": initial.delta}),
                              ("unbiased", {"cv0": 0., "cv1": 1.}),
                              ("no_information", {"cv1": 0.})):
        constrained = fit_conditional(r, dt, proxy, initial, fixed=common | fixed,
                                      start=full.model, nodes=nodes, multistart=True)
        if not constrained.success:
            raise ArithmeticError(f"Table 6 optimization failed for {hypothesis}")
        constrained_fits[hypothesis] = constrained
    strongest_nested = max([fixed_shape, *constrained_fits.values()], key=lambda fit: fit.loglik)
    if strongest_nested.loglik > full.loglik + 1e-6:
        retry = fit_conditional(r, dt, proxy, initial, fixed=common,
                                start=strongest_nested.model, nodes=nodes)
        if not retry.success or retry.loglik + 1e-3 < strongest_nested.loglik:
            raise ArithmeticError("Table 6 could not release a nested optimum")
        full = max((retry, strongest_nested), key=lambda fit: fit.loglik)
    return null, full, fixed_shape, constrained_fits


def table6(r, dt, proxy, initial, *, repetitions, rng, nodes=192, name="BTC",
           fixed_beta=False):
    """Fit Bates restrictions, then refit both sides on every bootstrap draw.

    The conditional bootstrap treats lagged implied predictors as fixed design.
    It redraws returns from the fitted physical null at each date's variance
    and horizon. Joint CIR paths are used separately in the power experiment.
    """
    common = {"beta": initial.beta} if fixed_beta else {}
    null, full, fixed_shape, constrained_fits = _fit_table6_models(
        r, dt, proxy, initial, common, nodes
    )
    restrictions = {
        "no_jumps_free_marks": (null, full, np.nan),
        "no_jumps_option_marks": (null, fixed_shape, chi_bar_p(_lr(fixed_shape, null))),
    }
    for hypothesis, constrained in constrained_fits.items():
        lr = _lr(full, constrained)
        if hypothesis == "no_information":
            p = chi_bar_p(lr)
        elif hypothesis == "unbiased":
            # The intercept is constrained nonnegative on the support of V.
            p = float((chi2.sf(lr, 1) + chi2.sf(lr, 2)) / 2)
        else:
            p = float(chi2.sf(lr, 1)) if min(full.model.lam, constrained.model.lam) > 1e-5 else np.nan
        restrictions[hypothesis] = (constrained, full, p)
    fits = {"SV": null, "SVJD": full, "SVJD_option_marks": fixed_shape}
    fits.update({key: value[0] for key, value in restrictions.items()
                 if not key.startswith("no_jumps")})
    for key, fit in fits.items():
        density = fourier_density(r, dt, fit.model.variance(proxy), fit.model, nodes=nodes * 2)
        if not np.all(density > 0) or abs(np.log(density).sum() - fit.loglik) > .05:
            raise ArithmeticError(f"Fourier likelihood did not converge for {key}; increase nodes")

    null_r, _ = simulate_returns(
        null.model, np.broadcast_to(null.model.variance(proxy), (repetitions, len(proxy))),
        dt, rng, steps=64
    )
    boot = {"no_jumps_free_marks": [], "no_jumps_option_marks": []}
    for draw in np.atleast_2d(null_r):
        draw_null, draw_full, draw_target, _ = _fit_table6_models(
            draw, dt, proxy, initial, common, nodes
        )
        boot["no_jumps_free_marks"].append(_lr(draw_full, draw_null))
        boot["no_jumps_option_marks"].append(_lr(draw_target, draw_null))

    tests = []
    for hypothesis, (restricted, unrestricted, p) in restrictions.items():
        lr = _lr(unrestricted, restricted)
        tests.append(dict(series=name, hypothesis=hypothesis, n=len(r), lr=lr, p_reference=p,
                          p_bootstrap=bootstrap_p(lr, boot[hypothesis]) if hypothesis in boot else np.nan,
                          repetitions=repetitions if hypothesis in boot else 0,
                          reference={"no_jumps_free_marks": "unidentified_marks",
                                     "no_jumps_option_marks": "chi_bar_0_1",
                                     "no_information": "chi_bar_0_1",
                                     "unbiased": "chi_bar_1_2",
                                     "delta_equals_options": "chi2_1_reference_if_positive_lambda"}[hypothesis]))
    records = [dict(series=name, model=key, n=len(r), loglik=fit.loglik, success=fit.success,
                    beta_fixed=fixed_beta, **asdict(fit.model)) for key, fit in fits.items()]
    bootstrap_rows = pd.DataFrame(boot).assign(series=name)
    bootstrap_rows.insert(0, "replicate", np.arange(1, repetitions + 1))
    return pd.DataFrame(records), pd.DataFrame(tests), bootstrap_rows


def _wednesday_series(dates, values):
    series = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(), index=pd.to_datetime(dates))
    return series[series.index.day_of_week == 2].dropna().sort_index()


def weekly_transitions(prices):
    """Use only consecutive Wednesdays. A missing quote cannot create a weekly return."""
    if prices.index.has_duplicates or not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError("Weekly prices must be finite, positive and unique by date")
    out = pd.DataFrame(dict(date_start=prices.index[:-1], date_end=prices.index[1:],
                            log_return=np.diff(np.log(prices))))
    return out[out.date_end - out.date_start == pd.Timedelta(days=7)].reset_index(drop=True)


def attach_variance(transitions, predictor):
    if predictor.date.duplicated().any():
        raise ValueError("One variance forecast per date is required")
    matched = transitions.merge(predictor.rename(columns={"date": "date_start"}), on="date_start",
                                how="inner", validate="many_to_one")
    if "available_at" in matched and "timestamp_utc_start" in matched:
        available = pd.to_datetime(matched.available_at, utc=True)
        starts = pd.to_datetime(matched.timestamp_utc_start, utc=True)
        matched = matched.loc[available.notna() & available.le(starts)].copy()
    matched["dt"] = (matched.date_end - matched.date_start).dt.days / 365
    return matched.sort_values(["date_start", "date_end"]).reset_index(drop=True)


def btc_weekly_transitions(trades, sample):
    """Same-contract pair of the first trades within five minutes of 14:00 UTC."""
    contracts = trades.loc[
        trades.currency.eq("BTC") & trades.kind.eq("future")
        & trades.settlement.eq("inverse") & trades.is_quarterly
        & trades.combo_id.isna() & trades.combo_trade_id.isna() & trades.block_trade_id.isna(),
        ["date", "instrument_name", "timestamp_utc", "expiry", "price", "trade_seq"],
    ].copy()
    contracts.date = pd.to_datetime(contracts.date)
    window_start = pd.to_datetime(contracts.date, utc=True) + pd.Timedelta(sample["primary_window"][0] + ":00")
    offset = contracts.timestamp_utc - window_start
    valid = (contracts.date.between(sample["start_date"], sample["end_date"])
             & contracts.date.dt.day_of_week.eq(2)
             & offset.between(pd.Timedelta(0), pd.Timedelta(minutes=5))
             & contracts.expiry.gt(contracts.timestamp_utc)
             & np.isfinite(contracts.price) & contracts.price.gt(0))
    contracts = contracts.loc[valid].sort_values(["timestamp_utc", "trade_seq"])
    contracts = contracts.drop_duplicates(["date", "instrument_name"])
    starts = contracts.rename(columns={"date": "date_start", "timestamp_utc": "timestamp_utc_start",
                                        "price": "price_start"})
    starts["date_end"] = starts.date_start + pd.Timedelta(days=7)
    ends = contracts[["date", "instrument_name", "timestamp_utc", "price"]].rename(columns={
        "date": "date_end", "timestamp_utc": "timestamp_utc_end", "price": "price_end",
    })
    pairs = starts.merge(ends, on=["date_end", "instrument_name"], validate="one_to_one")
    pairs = pairs.sort_values(["date_start", "expiry", "instrument_name"]).drop_duplicates("date_start")
    pairs["log_return"] = np.log(pairs.price_end / pairs.price_start)
    return pairs[["date_start", "date_end", "instrument_name", "expiry", "timestamp_utc_start",
                  "timestamp_utc_end", "price_start", "price_end", "log_return"]]


def return_samples(transitions):
    weekly = transitions.loc[transitions.date_end - transitions.date_start == pd.Timedelta(days=7)]
    if len(weekly) < 5:
        raise ValueError("At least five weekly returns are required")
    largest = weekly.log_return.abs().idxmax()
    return (("all", weekly, None), ("without_largest_week", weekly.drop(index=largest), weekly.loc[largest]))


def return_summary(returns):
    r = np.asarray(returns, float)
    return dict(n=len(r), mean_pct_pa=100 * r.mean() / WEEK,
                sd_pct_annualized=100 * r.std(ddof=1) / np.sqrt(WEEK),
                skewness=float(skew(r, bias=False)),
                excess_kurtosis=float(kurtosis(r, fisher=True, bias=False)))


_COUNTS = np.arange(12)
_LOG_FACTORIAL = gammaln(_COUNTS + 1)


def _merton_fit(r, marks, *, start=None):
    """Constant-variance spot benchmark. Evaluate the Fourier Gaussian limit analytically."""
    scale = np.std(r, ddof=0)
    if scale <= 0:
        raise ValueError("The spot benchmark requires nonconstant returns")
    mean = float(np.mean(r))
    null_ll = float((-0.5 * np.log(2 * np.pi * scale**2) - 0.5 * ((r - mean) / scale)**2).sum())
    if marks is None:
        return null_ll, np.array([mean, scale, 0.0])
    kbar, delta = marks
    jump_mean = np.log1p(kbar) - delta**2 / 2
    offsets = _COUNTS[:, None] * jump_mean
    extra_variance = _COUNTS[:, None] * delta**2

    def fit_eval(x):
        loc, log_scale, weekly_rate = x
        baseline_var = scale**2 * np.exp(2 * log_scale)
        variance = baseline_var + extra_variance
        residual = r - mean - loc * scale - offsets
        individual = (-0.5 * (np.log(2 * np.pi * variance) + residual**2 / variance)
                      + (xlogy(_COUNTS, weekly_rate) - weekly_rate - _LOG_FACTORIAL)[:, None])
        total = logsumexp(individual, axis=0)
        post = np.exp(individual - total)
        gradient = np.array([np.sum(post * residual / variance) * scale,
                             np.sum(post * (residual**2 / variance - 1) / variance) * baseline_var,
                             np.sum(post * _COUNTS[:, None]) / weekly_rate - len(r)])
        return -float(total.sum()), -gradient

    # Optimize positive intensity and compare explicitly with the boundary.
    x0 = [0., -.05, .01] if start is None else start
    opt = minimize(fit_eval, x0, jac=True, method="L-BFGS-B",
                   bounds=[(-5., 5.), (-4., 1.), (1e-9, .8)],
                   options={"ftol": 1e-11, "gtol": 2e-5})
    if not opt.success:
        opt = minimize(lambda x: fit_eval(x)[0], opt.x, method="Nelder-Mead",
                       bounds=[(-5., 5.), (-4., 1.), (1e-9, .8)],
                       options={"maxiter": 800})
        if not opt.success:
            raise ArithmeticError("Spot jump likelihood optimization failed")
    if -opt.fun <= null_ll + 1e-8:
        return null_ll, np.array([mean, scale, 0.0])
    loc, log_scale, weekly_rate = opt.x
    return -float(opt.fun), np.array([mean + loc * scale, np.exp(log_scale) * scale, weekly_rate])


def spot_jump_test(r, *, marks=PAPER_JUMPS, rng, repetitions, before_trimming=None):
    """Test the article's fixed mark distribution against a constant-variance null."""
    null_ll, null = _merton_fit(r, None)
    full_ll, full = _merton_fit(r, marks)
    observed = max(0., 2 * (full_ll - null_ll))
    if before_trimming is not None:
        _, null = _merton_fit(before_trimming, None)
    draws = rng.normal(null[0], null[1], (repetitions, len(r) + int(before_trimming is not None)))
    if before_trimming is not None:
        # Repeat the same data-dependent trimming operation under the null.
        largest = np.abs(draws).argmax(axis=1)
        draws = draws[np.arange(draws.shape[1])[None, :] != largest[:, None]].reshape(repetitions, len(r))
    simulated = []
    for draw in draws:
        draw_null, _ = _merton_fit(draw, None)
        draw_full, _ = _merton_fit(draw, marks)
        simulated.append(max(0., 2 * (draw_full - draw_null)))
    return dict(test="spot_constant_variance_fixed_paper_marks", lr=observed,
                p_bootstrap=bootstrap_p(observed, simulated), p_chi_bar=chi_bar_p(observed),
                lambda_pa=full[2] / WEEK, kbar_fixed=marks[0], delta_fixed=marks[1],
                bootstrap_repetitions=repetitions), simulated


def _read_frame(path):
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    for name in ("date", "date_start", "date_end"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], format="%Y-%m-%d")
    return frame


def _cir_row(name, prices):
    from .vol_timeseries import fit_cir

    fit = fit_cir((prices.to_numpy() / 100)**2, np.diff(prices.index) / np.timedelta64(1, "D") / 365)
    return dict(series=name, n=len(prices), date_start=prices.index.min(), date_end=prices.index.max(),
                alpha=fit.alpha, beta=fit.beta, sigma_v=fit.sigma_v, loglik=fit.loglik,
                alpha_se=fit.se["alpha"], beta_se=fit.se["beta"], sigma_v_se=fit.se["sigma_v"],
                half_life_months=fit.half_life_months, success=fit.success)


def _spot_data(fred_path, dm_path):
    if fred_path.exists():
        fred = _read_frame(fred_path)
        if "date" not in fred:
            fred = fred.rename(columns={"observation_date": "date"})
        if {"series", "value"} <= set(fred):
            fred = fred.pivot(index="date", columns="series", values="value").reset_index()
        if "DEXUSEU" in fred:
            yield ("USD_per_DM_equivalent", weekly_transitions(
                _wednesday_series(fred.date, fred.DEXUSEU) / DM_PER_EUR))
        if "EVZCLS" in fred:
            yield ("EVZ_CIR", _wednesday_series(fred.date, fred.EVZCLS))
    if dm_path and dm_path.exists():
        dm = _read_frame(dm_path)
        fx = _wednesday_series(dm.date, dm.usd_per_dm) if "usd_per_dm" in dm else (
            1 / _wednesday_series(dm.date, dm.DEXGEUS))
        yield ("USD_per_DM_spot_1984_1991",
               weekly_transitions(fx.loc["1984-01-04":"1991-06-19"]))


def _write_spot(args, out, repetitions, rng):
    tables, bootstraps, cir = [], [], []
    for name, data in _spot_data(args.fred, args.historical_dm):
        if name.endswith("_CIR"):
            cir.append(_cir_row(name.removesuffix("_CIR"), data))
            continue
        data.assign(series=name).to_csv(out / f"weekly_{name}.csv", index=False)
        for sample, selected, excluded in return_samples(data):
            r = selected.log_return.to_numpy()
            test, simulated = spot_jump_test(r, rng=rng, repetitions=repetitions, before_trimming=(
                data.log_return.to_numpy() if excluded is not None else None
            ))
            tables.append(dict(series=name, sample=sample, status="estimated", **return_summary(r), **test,
                               excluded_date_end=None if excluded is None else excluded.date_end,
                               excluded_log_return=None if excluded is None else excluded.log_return))
            bootstraps.extend(dict(series=name, sample=sample, replicate=i + 1, lr=value)
                              for i, value in enumerate(simulated))
    if args.dvol and args.dvol.exists():
        dvol = _read_frame(args.dvol)
        if "currency" in dvol:
            dvol = dvol[dvol.currency == "BTC"]
        values = dvol.dvol if "dvol" in dvol else dvol.close
        prices = _wednesday_series(dvol.date, values)
        if len(prices) >= 5:
            cir.append(_cir_row("BTC_DVOL", prices))
        else:
            print(f"BTC DVOL CIR skipped: only {len(prices)} valid Wednesday values", flush=True)
    if cir:
        pd.DataFrame(cir).to_csv(out / "cir_external.csv", index=False)
    if tables:
        pd.DataFrame(bootstraps).to_csv(out / "table7_spot_bootstrap.csv", index=False)
    return tables


def _write_btc(args, params, sample_config, out, repetitions, rng):
    if args.btc_returns is not None:
        data = _read_frame(args.btc_returns)
    elif args.btc_trades.exists():
        columns = ["currency", "kind", "settlement", "is_quarterly", "combo_id", "combo_trade_id",
                   "block_trade_id", "date", "instrument_name", "timestamp_utc", "expiry", "price",
                   "trade_seq"]
        btc = pd.read_parquet(args.btc_trades, columns=columns, filters=[
            ("kind", "==", "future"), ("currency", "==", "BTC")
        ])
        data = btc_weekly_transitions(btc, sample_config)
    else:
        return []
    data = data.sort_values(["date_start", "date_end"]).reset_index(drop=True)
    if not np.all(np.isfinite(data.log_return) & (data.date_end > data.date_start)):
        raise ValueError("BTC transitions require finite returns and ordered dates")
    if {"instrument_start", "instrument_end"} <= set(data) and not data.instrument_start.eq(
        data.instrument_end
    ).all():
        raise ValueError("A BTC return must use the same futures contract at both observations")
    if data.date_start.duplicated().any():
        raise ValueError("Expected one BTC transition per start date")
    data.to_csv(out / "weekly_BTC_futures.csv", index=False)
    if (data.date_end - data.date_start == pd.Timedelta(days=7)).sum() < 5:
        if args.fit_btc:
            raise ValueError("At least five weekly BTC transitions are required")
        print("BTC descriptive moments skipped: fewer than five verified same-contract weeks", flush=True)
        return []
    if args.fit_btc:
        if args.btc_variance is None or params is None:
            raise ValueError("Table 6 requires --btc-variance and option parameters")
        matched = attach_variance(data, _read_frame(args.btc_variance))
        outputs = table6(matched.log_return.to_numpy(), matched.dt.to_numpy(),
                         matched.variance.to_numpy(), ReturnModel(**params),
                         repetitions=repetitions, rng=rng, nodes=args.fourier_nodes,
                         fixed_beta=args.fixed_beta)
        for name, result in zip(("table6_fits", "table6_tests", "table6_bootstrap"), outputs):
            verified = {"available_at", "timestamp_utc_start"} <= set(matched)
            result.assign(predictor_timing="verified" if verified else "contemporaneous_unverified").to_csv(
                out / f"{name}.csv", index=False
            )

    rows, bootstrap_rows = [], []
    for sample, selected, excluded in return_samples(data):
        status = "estimated" if args.fit_btc else "descriptive_available_cache"
        result = dict(series="BTC_futures", sample=sample, status=status,
                      **return_summary(selected.log_return),
                      excluded_date_end=None if excluded is None else excluded.date_end,
                      excluded_log_return=None if excluded is None else excluded.log_return)
        if args.fit_btc:
            test, simulated = spot_jump_test(
                selected.log_return.to_numpy(), marks=(params.get("kbar", 0.), params["delta"]),
                rng=rng, repetitions=repetitions,
                before_trimming=data.loc[
                    data.date_end - data.date_start == pd.Timedelta(days=7), "log_return"
                ].to_numpy() if excluded is not None else None,
            )
            test["test"] = "constant_variance_fixed_BTC_option_marks"
            result.update(test)
            bootstrap_rows.extend(dict(sample=sample, replicate=i + 1, lr=stat)
                                  for i, stat in enumerate(simulated))
        rows.append(result)
    if bootstrap_rows:
        pd.DataFrame(bootstrap_rows).to_csv(out / "table7_btc_bootstrap.csv", index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fred", type=Path, default=Path("data/cache/fred.parquet"))
    parser.add_argument("--historical-dm", type=Path, default=Path("data/cache/dm_spot.parquet"))
    parser.add_argument("--dvol", type=Path)
    parser.add_argument("--btc-returns", type=Path)
    parser.add_argument("--btc-trades", type=Path, default=Path("data/cache/deribit_trades.parquet"))
    parser.add_argument("--btc-variance", type=Path)
    parser.add_argument("--option-params", type=Path)
    parser.add_argument("--fit-btc", action="store_true", help="Run Table 6 after the upstream simulation gates")
    parser.add_argument("--fixed-beta", action="store_true", help="Fix beta at the supplied physical CIR estimate")
    parser.add_argument("--fourier-nodes", type=int, default=192, help="Quadrature order for Table 6")
    parser.add_argument("--skip-power", action="store_true")
    parser.add_argument("--skip-series", action="store_true", help="Run the synthetic power experiment alone")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    repetitions = config["simulation"]["time_series_repetitions"]
    if repetitions < 1:
        raise ValueError("At least one time-series replication is required")
    seed = np.random.SeedSequence(config["seed"])
    power_seed, spot_seed, btc_seed = seed.spawn(3)
    params = (yaml.safe_load(args.option_params.read_text()) if args.option_params
              else config.get("returns_test", {}).get("btc_options"))
    if args.fit_btc and (args.skip_series or args.btc_variance is None or params is None):
        parser.error("--fit-btc requires --btc-variance and option parameters, with the series stage enabled")
    if args.fourier_nodes < 32:
        parser.error("--fourier-nodes must be at least 32")
    started = time.monotonic()
    if not args.skip_power:
        from .returns_power import write_power

        write_power(out, repetitions, config["simulation"]["power_sample_sizes_weeks"], power_seed)
    if not args.skip_series:
        rows = _write_spot(args, out, repetitions, np.random.default_rng(spot_seed))
        rows.extend(_write_btc(args, params, config["sample"], out, repetitions,
                               np.random.default_rng(btc_seed)))
        if rows:
            pd.DataFrame(rows).to_csv(out / "table7.csv", index=False)
    print(f"WP3 completed in {time.monotonic() - started:.1f} seconds")


if __name__ == "__main__":
    main()
