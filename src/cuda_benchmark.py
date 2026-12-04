"""Time CPU/CUDA fits on 104 synthetic Wednesdays with exact intraday clocks.

Run with one BLAS thread per backend for a reproducible baseline:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.cuda_benchmark --quotes 300
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from .cuda_estimate import cuda_projection, device_metadata, source_hashes
from .estimate import _PreparedPanel, _fit_prepared
from .estimate_benchmark import _PARAMS, _timestamp_offsets, make_panel
from .joint_fit import joint_comparison


def _timed(function, repetitions=1):
    elapsed = []
    for _ in range(repetitions):
        started = perf_counter()
        result = function()
        elapsed.append(perf_counter() - started)
    return median(elapsed), result


def _run(panel, variance, args, backend):
    context = (cuda_projection(device=args.device, min_work=args.min_work, cache_mib=args.cache_mib)
               if backend == "cuda" else nullcontext())
    with context as dispatch:
        preparation, prepared = _timed(lambda: _PreparedPanel(panel))
        startup, _ = _timed(lambda: prepared.surface(_PARAMS, variance))
        price_time, _ = _timed(lambda: prepared.surface(_PARAMS, variance, derivative=False), args.repeats)
        surface, (price, vega) = _timed(lambda: prepared.surface(_PARAMS, variance), args.repeats)
        trials = [replace(_PARAMS, lam=_PARAMS.lam + offset * 1e-5) for offset in range(-7, 7)]
        weights = np.random.default_rng(args.seed + 1).normal(size=len(prepared.time))
        adjoint, score = _timed(lambda: prepared.weighted_fourier_corrections(trials, variance, weights), args.repeats)
        profile, _ = _timed(lambda: prepared.profile(_PARAMS, prepared.bs_variance))
        elapsed = dict(prepare=preparation, first_surface=startup, price=price_time, price_vega=surface,
                       weighted_corrections=adjoint, daily_profile=profile)
        warm_start = None if args.cold_start else replace(_PARAMS, alpha=.43, beta=1.35, sigma_v=.49, delta=.25)
        fits, fit_summary = {}, {}
        for model in ("SV", "SVJD"):
            started = perf_counter()
            fit = _fit_prepared(prepared, model, warm_start, False, args.max_nfev)
            elapsed[model] = perf_counter() - started
            fit_summary[model] = dict(success=fit.success, nfev=fit.nfev, loglik=fit.loglik,
                                      params=asdict(fit.params), message=fit.message)
            fits[model] = fit
        if args.joint_iterations:
            elapsed["joint"], result = _timed(lambda: joint_comparison(
                panel, sv_fit=fits["SV"], svjd_fit=fits["SVJD"], bootstrap_repetitions=0,
                maxiter=args.joint_iterations,
            ))
            for fit in (result.svc, result.sv_unrestricted, result.svjdc):
                fit_summary[fit.model] = dict(success=fit.success, niter=fit.niter, loglik=fit.loglik,
                                              params=asdict(fit.params), message=fit.message)
        report = dict(groups=len(prepared.groups), seconds=elapsed, fits=fit_summary)
        if dispatch is not None:
            report.update(device_metadata(args.device), dispatch=dict(dispatch))
    return report, (price, vega, score, fits)


def _max_diff(first, second):
    return float(np.max(np.abs(first - second)))


def _compare(cpu, cuda):
    price, vega, score, fits = cpu
    result = dict(price_max_abs=_max_diff(price, cuda[0]), vega_max_abs=_max_diff(vega, cuda[1]),
                  weighted_correction_max_abs=_max_diff(score, cuda[2]), fits={})
    agrees = (result["price_max_abs"] <= 3e-13 and result["vega_max_abs"] <= 3e-11
              and np.allclose(score, cuda[2], atol=2e-10, rtol=2e-12))
    for model, first in fits.items():
        second = cuda[3][model]
        price_error = _max_diff(first.fitted, second.fitted)
        variance_error = _max_diff(first.variance, second.variance)
        ll_error = abs(first.loglik - second.loglik)
        params = np.array(list(asdict(first.params).values()))
        alternative = np.array(list(asdict(second.params).values()))
        agree = (first.success and second.success and price_error <= 2e-7 and variance_error <= 2e-5
                 and ll_error <= .001 and np.allclose(params, alternative, atol=2e-6, rtol=1e-4))
        result["fits"][model] = dict(price_max_abs=price_error, variance_max_abs=variance_error,
                                     loglik_abs=ll_error, params_max_abs=_max_diff(params, alternative),
                                     agrees=bool(agree))
        agrees &= agree
    result["agrees"] = bool(agrees)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--quotes", type=int, default=300, help="trades per Wednesday")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--min-work", type=int, default=1_000_000, help="CPU cutoff in quote-frequency-node products")
    parser.add_argument("--cache-mib", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--max-nfev", type=int, default=150)
    parser.add_argument("--joint-iterations", type=int, default=0, help="also fit joint models with this iteration cap")
    parser.add_argument("--cold-start", action="store_true", help="use estimator defaults and both SVJD starts")
    parser.add_argument("--timestamp-parquet", type=Path, help="local file supplying UTC offsets for synthetic quotes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if min(args.quotes, args.repeats, args.max_nfev, args.cache_mib) < 1:
        parser.error("quotes, repeats, max-nfev and cache-mib must be positive")
    if min(args.seed, args.device, args.min_work, args.joint_iterations) < 0:
        parser.error("seed, device, min-work and joint-iterations must be nonnegative")
    offsets = _timestamp_offsets(args.timestamp_parquet) if args.timestamp_parquet else None
    panel, variance = make_panel(args.quotes, offsets=offsets, seed=args.seed)
    report = dict(source="synthetic", precision="float64", source_sha256=source_hashes(),
                  seed=args.seed, weeks=len(variance), quotes=len(panel.day),
                  min_work=args.min_work, cache_mib=args.cache_mib, cold_start=args.cold_start,
                  max_nfev=args.max_nfev, joint_iterations=args.joint_iterations)
    results = {}
    backends = ("cpu", "cuda") if args.backend == "both" else (args.backend,)
    for backend in backends:
        print(f"Timing {backend.upper()} on {len(panel.day):,} synthetic trades", file=sys.stderr, flush=True)
        report[backend], results[backend] = _run(panel, variance, args, backend)
    if len(results) == 2:
        report["comparison"] = _compare(results["cpu"], results["cuda"])
        report["speedup"] = {key: elapsed / report["cuda"]["seconds"][key]
                             for key, elapsed in report["cpu"]["seconds"].items()}
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if report.get("comparison", {}).get("agrees", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
