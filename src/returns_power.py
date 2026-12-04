"""Parametric calibration and power for jumps with the option-implied mark law."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from .returns_test import ReturnModel, WEEK, chi_bar_p, simulate_returns


# Table 5: common SVJDC alpha, sigma_v and rho, constrained time-series beta,
# and the option-implied jump law. Option frequency is a scenario assumption.
PAPER_SVJDC = ReturnModel(alpha=.002, beta=.17, sigma_v=.122, rho=.126,
                          lam=.55, kbar=-.004, delta=.076)


def _paths(model, n, repetitions, rng):
    r = np.empty((repetitions, n))
    v = np.empty_like(r)
    current = rng.gamma(2 * model.alpha / model.sigma_v**2,
                        model.sigma_v**2 / (2 * model.beta), repetitions)
    for i in range(n):
        v[:, i] = current
        r[:, i], current = simulate_returns(model, current, WEEK, rng, steps=64)
    return r, v


class MarkDensity:
    """FFT density for each jump count, interpolated in starting variance.

    Most weekly Poisson mass at the fitted upper bound (20/year) falls in
    counts 0–5. Positive-frequency diffusion CFs use WP1 once per variance grid.
    """

    def __init__(self, model, maximum_variance, *, points=65536, variance_nodes=169):
        from .pricing import log_characteristic

        self.reference_variance = model.alpha * WEEK
        self.v_step = np.log1p(maximum_variance / self.reference_variance) / (variance_nodes - 1)
        v = self.reference_variance * np.expm1(self.v_step * np.arange(variance_nodes))
        self.half_width = 1.
        self.dx = 2 * self.half_width / points
        u = 2 * np.pi * np.fft.rfftfreq(points, d=self.dx)
        jump_mean = np.log1p(model.kbar) - model.delta**2 / 2
        jump_log_cf = 1j * u * jump_mean - .5 * model.delta**2 * u**2
        no_jumps = model.pricing_params(jumps=False)
        self.counts = np.arange(7)
        self.log_factorial = gammaln(self.counts + 1)
        self.grid = np.empty((len(self.counts), variance_nodes, points), dtype=np.float32)
        for i in range(0, variance_nodes, 8):
            log_phi = log_characteristic(u, WEEK, v[i:i + 8, None], no_jumps,
                                         variance_drift=model.cv - 0.5)
            for k in self.counts:
                # The exact characteristic factor for the sum of k jump marks.
                phi = np.exp(log_phi + k * jump_log_cf)
                pdf = np.fft.fftshift(np.fft.irfft(phi.conj(), n=points), axes=-1) / self.dx
                self.grid[k, i:i + 8] = np.log(np.maximum(pdf, 1e-14))

    def condition(self, v):
        row = np.log1p(v / self.reference_variance) / self.v_step
        row_index = np.minimum(row.astype(int), self.grid.shape[1] - 2)
        return row_index, row - row_index

    def _evaluate(self, x, row, row_weight):
        col = (np.clip(x, -.999, .999) + self.half_width) / self.dx
        col_index = col.astype(int)
        w = col - col_index

        def at(offset):
            column = col_index + offset
            return (self.grid[:, row, column] * (1 - row_weight)
                    + self.grid[:, row + 1, column] * row_weight)

        previous, left, right, following = [at(offset) for offset in (-1, 0, 1, 2)]
        left_slope = (right - previous) / 2
        right_slope = (following - left) / 2
        quadratic = 3 * (right - left) - 2 * left_slope - right_slope
        cubic = 2 * (left - right) + left_slope + right_slope
        return (left + w * (left_slope + w * (quadratic + w * cubic)),
                (left_slope + w * (2 * quadratic + 3 * w * cubic)) / self.dx)

    def lr(self, r, v):
        """Refit the weekly location under both hypotheses and λ under H1."""
        row, row_weight = self.condition(v)
        drift_scale = max(np.sqrt(v.mean() * WEEK / len(v)), 1e-5)

        def values(drift):
            return self._evaluate(r - drift_scale * drift, row, row_weight)

        def null_loss(x):
            log_pdf, slope = values(x[0])
            return -float(log_pdf[0].sum()), np.array([slope[0].sum() * drift_scale])

        def alt_loss(x):
            log_pdf, slope = values(x[0])
            rate = x[1]
            individual = log_pdf + (self.counts * np.log(rate) - rate - self.log_factorial)[:, None]
            total = logsumexp(individual, axis=0)
            post = np.exp(individual - total)
            gradient = [np.sum(post * slope) * drift_scale,
                        len(r) - np.sum(post * self.counts[:, None]) / rate]
            return -float(total.sum()), np.asarray(gradient)

        def fit(loss, start, bounds):
            opt = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 80, "ftol": 1e-14, "gtol": 1e-8})
            if not opt.success:
                opt = minimize(lambda x: loss(x)[0], opt.x, method="Nelder-Mead", bounds=bounds,
                               options={"maxiter": 350, "xatol": 1e-6})
                if not opt.success:
                    raise ArithmeticError("Power likelihood optimization failed")
            return opt

        # The compensator shifts the location by −λk̄dt, absorbed in c0 in
        # both models. Bounds are many sampling errors wide in this design.
        null = fit(null_loss, [0.], [(-16., 16.)])
        alt = fit(alt_loss, [null.x[0], WEEK * .55], [(-16., 16.), (1e-9, WEEK * 20)])
        lr = 2 * (null.fun - alt.fun)
        return lr if lr > 1e-7 and alt.x[1] > 1e-8 else 0.


def _wilson(hits, n):
    z = norm.ppf(.975)
    p = hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    width = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0., center - width), min(1., center + width)


def _bootstrap_pvalues(calibration, lr):
    sorted_lr = np.sort(calibration)
    exceed = len(sorted_lr) - np.searchsorted(sorted_lr, np.asarray(lr) - 1e-10, side="left")
    return (1 + exceed) / (len(sorted_lr) + 1)


def run_power(n_weeks, repetitions, seed, *, model=PAPER_SVJDC):
    sizes = sorted(set(n_weeks))
    if not sizes or min(sizes) < 10:
        raise ValueError("Power requires sample sizes of at least ten weeks")
    generators = map(np.random.default_rng, seed.spawn(3))
    null = replace(model, lam=0.)
    streams = [_paths(dgp, sizes[-1], repetitions, rng)
               for dgp, rng in zip((null, null, model), generators)]
    kernel = MarkDensity(model, max(float(v.max()) for _, v in streams) * 1.001)
    rows, draws = [], []
    labels = ("bootstrap_null", "size_null", "option_jump_alternative")
    for n in sizes:
        values = [np.array([kernel.lr(r[:n], v[:n]) for r, v in zip(returns, variances)])
                  for returns, variances in streams]
        calibration, null_lr, alt_lr = values
        critical_rank = int(np.floor(.05 * (repetitions + 1)))
        critical = np.sort(calibration)[-critical_rank] if critical_rank > 0 else np.inf
        size_p, power_p = (_bootstrap_pvalues(calibration, lr) for lr in (null_lr, alt_lr))
        size_hits, power_hits = ((p <= .05).sum() for p in (size_p, power_p))
        size_lo, size_hi = _wilson(size_hits, repetitions)
        power_lo, power_hi = _wilson(power_hits, repetitions)
        rows.append(dict(n_weeks=n, years=n * WEEK, repetitions_per_stream=repetitions,
                         level=.05, bootstrap_critical_lr=critical,
                         size_rejections=size_hits, size=size_hits / repetitions,
                         size_ci_low=size_lo, size_ci_high=size_hi,
                         power_rejections=power_hits, power=power_hits / repetitions,
                         power_ci_low=power_lo, power_ci_high=power_hi,
                         size_chi_bar=np.mean([chi_bar_p(lr) <= .05 for lr in null_lr]),
                         power_chi_bar=np.mean([chi_bar_p(lr) <= .05 for lr in alt_lr])))
        for design, lr, p in zip(labels, values, (np.full(repetitions, np.nan), size_p, power_p)):
            draws.extend(dict(n_weeks=n, design=design, replicate=i + 1, lr=stat, p_bootstrap=pvalue)
                         for i, (stat, pvalue) in enumerate(zip(lr, p)))
        print(f"WP3 power n={n}: power={power_hits}/{repetitions}, size={size_hits}/{repetitions}",
              flush=True)
    return pd.DataFrame(rows), pd.DataFrame(draws)


def _crossing(curve):
    high = np.flatnonzero(curve.power.to_numpy() >= .80)
    if len(high) == 0:
        return dict(years_to_80=np.nan, lower_years=curve.years.iloc[-1], upper_years=np.nan,
                    method="not_reached_on_grid")
    i = high[0]
    upper = curve.iloc[i]
    if i == 0:
        return dict(years_to_80=np.nan, lower_years=0., upper_years=upper.years,
                    method="reached_at_first_design")
    lower = curve.iloc[i - 1]
    fraction = (.80 - lower.power) / (upper.power - lower.power)
    return dict(years_to_80=lower.years + fraction * (upper.years - lower.years),
                lower_years=lower.years, upper_years=upper.years, method="linear_interpolation")


def power_tolerance_sensitivity(draws):
    rows = []
    for n, group in draws.groupby("n_weeks"):
        designs = {name: part.lr.to_numpy() for name, part in group.groupby("design")}
        for tolerance in (0., 1e-6, 1e-5, 1e-4):
            calibration, size, alt = [
                np.where(designs[name] > tolerance, designs[name], 0.)
                for name in ("bootstrap_null", "size_null", "option_jump_alternative")
            ]
            rank = int(np.floor(.05 * (len(calibration) + 1)))
            critical = np.sort(calibration)[-rank] if rank > 0 else np.inf
            rows.append(dict(n_weeks=n, zero_lr_tolerance=tolerance, bootstrap_critical_lr=critical,
                             size=np.mean(_bootstrap_pvalues(calibration, size) <= .05),
                             power=np.mean(_bootstrap_pvalues(calibration, alt) <= .05)))
    return pd.DataFrame(rows)


def plot_power(curve, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axis = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
    axis.axhline(.80, color="#808080", linestyle="--", linewidth=1, label="80% power")
    axis.errorbar(curve.years, curve.power, marker="o", color="#006B72", linewidth=2, capsize=4,
                  yerr=np.vstack([curve.power - curve.power_ci_low, curve.power_ci_high - curve.power]),
                  label="Option-implied jump design (95% MC intervals)")
    axis.plot(curve.years, curve["size"], "o:", color="#B4552A", label="Size under no jumps")
    axis.set_xticks(curve.years, [str(n) for n in curve.n_weeks])
    axis.set(xlabel="Weekly returns", ylabel="Rejection rate", ylim=(0, 1.04),
             title="Power to detect Bates SVJDC-sized jumps")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(loc="lower right", bbox_to_anchor=(1, .14), frameon=False, fontsize=9)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def write_power(out: Path, repetitions, sizes, seed):
    started = time.monotonic()
    curve, statistics = run_power(sizes, repetitions, seed)
    curve.to_csv(out / "power.csv", index=False)
    statistics.to_csv(out / "power_lrs.csv", index=False)
    power_tolerance_sensitivity(statistics).to_csv(out / "power_tolerance.csv", index=False)
    pd.DataFrame([dict(**_crossing(curve), **asdict(PAPER_SVJDC), cir_substeps=64,
                            seed=seed.entropy, seed_spawn_key=seed.spawn_key,
                            critical_values="independent_parametric_null",
                            known_nuisance="CIR parameters and observed beginning-of-week variance",
                            fitted_nuisance="constant return drift",
                            elapsed_seconds=round(time.monotonic() - started, 2))]).to_csv(
        out / "power_design.csv", index=False)
    plot_power(curve, out / "power.png")
