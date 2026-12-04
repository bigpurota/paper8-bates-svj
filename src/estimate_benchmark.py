"""Synthetic runtime check on exact intraday timestamps and quarterly expiries.

Example: VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m src.estimate_benchmark
Pass --joint-iterations 10 for a bounded comparison that need not converge,
or 550 for production stopping limits. Optional archive metadata supplies
empirical UTC clock offsets. The benchmark always prices synthetic trades.
"""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

from .estimate import OptionPanel, _PreparedPanel, _fit_prepared
from .joint_fit import joint_comparison
from .pricing import BatesParams, characteristic
from .vol_timeseries import simulate_cir


_MILLISECOND_DAY = 86_400_000
_OPEN_TIME = 14 * 3_600_000
_WINDOW = 3 * 3_600_000
_PARAMS = BatesParams(.48, 1.25, .53, -.42, .65, -.07, .23)
_EXPIRIES = np.array([
    "2024-12-27", "2025-03-28", "2025-06-27", "2025-09-26", "2025-12-26",
    "2026-03-27", "2026-06-26", "2026-09-25", "2026-12-25", "2027-03-26",
], dtype="datetime64[D]")


def _timestamp_offsets(parquet):
    import pandas as pd

    records = pd.read_parquet(parquet, columns=["timestamp", "currency", "kind", "window"])
    selected = records["currency"].eq("BTC") & records["kind"].eq("option") & records["window"].eq("14-17")
    offsets = records.loc[selected, "timestamp"].to_numpy(dtype="int64") % _MILLISECOND_DAY - _OPEN_TIME
    offsets = offsets[(offsets >= 0) & (offsets < _WINDOW)]
    if not offsets.size:
        raise ValueError("The supplied archive contains no BTC option timestamps in 14:00–17:00 UTC")
    return offsets


def _synthetic_prices(t, strike, state, rates, call):
    """Independent Gil-Pelaez rule at each trade's exact maturity."""
    nodes, gauss_weights = roots_legendre(144)
    values = np.empty(t.size)
    for first in range(0, t.size, 4096):
        rows = slice(first, first + 4096)
        maturity, variance, k = t[rows, None], state[rows, None], strike[rows]
        cutoff = 23 / np.sqrt(maturity * variance)
        u = (nodes + 1) * cutoff / 2
        weights = gauss_weights * cutoff / (2 * np.pi * u)
        phase = np.exp(-1j * np.log(k[:, None]) * u)
        p2 = .5 + np.sum((phase * characteristic(u, maturity, variance, _PARAMS)).imag * weights, axis=1)
        p1 = .5 + np.sum((phase * characteristic(u - 1j, maturity, variance, _PARAMS)).imag * weights, axis=1)
        premium = np.where(call[rows], p1 - k * p2, k * (1 - p2) - (1 - p1))
        values[rows] = premium * np.exp(-rates[rows] * maturity[:, 0])
    return values


def make_panel(quotes, *, offsets=None, seed=20261204):
    """Simulate 104 Wednesdays with equal trades per day and two maturities."""
    rng = np.random.default_rng(seed)
    days = np.datetime64("2024-12-04") + 7 * np.arange(104)
    v = simulate_cir((.48, 1.4, .53), .36, np.full(len(days) - 1, 7 / 365), rng)
    expiry_days = (_EXPIRIES - days[:, None]).astype(int)
    shape = len(days), quotes
    first = np.argmax(expiry_days >= 8, axis=1)
    selected = first[:, None] + (rng.random(shape) > .58)
    time_offsets = rng.integers(0, _WINDOW, shape) if offsets is None else rng.choice(offsets, shape)
    # Wednesday 14:00 to Friday 08:00 subtracts six hours from the day count.
    t = (expiry_days[np.arange(len(days))[:, None], selected] - .25 - time_offsets / _MILLISECOND_DAY) / 365
    m = np.clip(rng.normal(0, 1.3, shape), -2.99, 2.99)
    k = np.exp(m * .60 * np.sqrt(t)).ravel()
    call = np.where(rng.random(shape).ravel() < .75, k >= 1, k < 1)
    t = t.ravel()
    rates = np.repeat(np.linspace(.031, .040, len(days)), quotes)
    premium = _synthetic_prices(t, k, np.repeat(v, quotes), rates, call)
    premium += np.clip(1 + .25 * np.abs(m.ravel()), 1, 1.8) * rng.normal(0, .00060, t.size)
    return OptionPanel(np.repeat(days, quotes), t, k, rates, call, premium), v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quotes", type=int, default=300)
    parser.add_argument("--joint-iterations", type=int, default=0)
    parser.add_argument("--timestamp-parquet", type=Path)
    args = parser.parse_args()
    offsets = _timestamp_offsets(args.timestamp_parquet) if args.timestamp_parquet else None
    if offsets is not None:
        print(f"Using empirical clock offsets from {len(offsets):,} trades", flush=True)
    panel, variance = make_panel(args.quotes, offsets=offsets)
    start = perf_counter()
    prepared = _PreparedPanel(panel)
    print(f"{len(panel.day):,} quotes, {len(prepared.groups)} maturity groups, preparation {perf_counter() - start:.3f}s", flush=True)
    prepared.surface(_PARAMS, variance)
    for derivative in (False, True):
        times = []
        for _ in range(4):
            start = perf_counter()
            prepared.surface(_PARAMS, variance, derivative=derivative)
            times.append(perf_counter() - start)
        print(f"Surface with derivative={derivative}: {median(times):.3f}s", flush=True)
    start = perf_counter()
    prepared.profile(_PARAMS, prepared.bs_variance)
    print(f"Daily profile: {perf_counter() - start:.3f}s", flush=True)
    if args.joint_iterations:
        fits = {}
        for model in ("SV", "SVJD"):
            start = perf_counter()
            fits[model] = _fit_prepared(prepared, model, _PARAMS, False, 150)
            fit = fits[model]
            print(f"{model}: {perf_counter() - start:.3f}s ({fit.nfev} evaluations, success={fit.success})", flush=True)
        start = perf_counter()
        fit = joint_comparison(panel, sv_fit=fits["SV"], svjd_fit=fits["SVJD"], bootstrap_repetitions=0,
                               maxiter=args.joint_iterations)
        print(f"Joint: {perf_counter() - start:.3f}s", flush=True)
        for model in (fit.svc, fit.sv_unrestricted, fit.svjdc):
            print(f"{model.model}: {model.niter} iterations, {model.message}", flush=True)


if __name__ == "__main__":
    main()
