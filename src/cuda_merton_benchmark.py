"""Compare CPU and FP64 CUDA DVJD fits on identical option panels."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from . import estimate
from .cuda_estimate import device_metadata
from .cuda_merton import merton_cuda
from .pricing import BatesParams


_COLUMNS = ("day", "maturity", "strike_over_forward", "rate", "is_call")
_TRUTH = BatesParams(.36, 1.15, lam=.55, kbar=-.08, delta=.38)
_START = replace(_TRUTH, alpha=.34, beta=1.09, lam=.65, kbar=-.05, delta=.34)
_CASES = {
    "typical": (_TRUTH, .4),
    "negative_jump_bound": (replace(_TRUTH, lam=60., kbar=-.85, delta=.003), .0001),
    "positive_jump_bound": (replace(_TRUTH, lam=60., kbar=1., delta=1.4), 16.),
    "rare_jump_bound": (replace(_TRUTH, lam=.0001, kbar=-.85, delta=.003), .0001),
}


def load_panel(path, market_premiums=False):
    requested = (*_COLUMNS, "premium_over_forward") if market_premiums else _COLUMNS
    if path.suffix == ".parquet":
        import pandas as pd

        frame = pd.read_parquet(path)
        if "day" not in frame:
            frame = frame.rename(columns={"date": "day"})
        columns = [frame[name].to_numpy() for name in requested]
    else:
        with np.load(path, allow_pickle=False) as archive:
            columns = [archive[name] for name in requested]
    if not market_premiums:
        columns.append(np.zeros(len(columns[0])))
    return estimate.OptionPanel(*columns)


def simulate_premiums(geometry, seed):
    prepared = estimate._PreparedPanel(geometry)
    rng = np.random.default_rng(seed)
    variance = .49 * np.exp(.2 * rng.standard_normal(prepared.ndays))
    clean = prepared.raw_fitted(prepared.surface(_TRUTH, variance, derivative=False))
    return replace(geometry, premium_over_forward=clean + .0006 * rng.standard_normal(len(clean)))


@contextmanager
def _time_mixture():
    original = estimate._merton_time_value
    stats = {"calls": 0, "seconds": 0.}

    def measured(*args):
        before = perf_counter()
        result = original(*args)
        stats["seconds"] += perf_counter() - before
        stats["calls"] += 1
        return result

    estimate._merton_time_value = measured
    try:
        yield stats
    finally:
        estimate._merton_time_value = original


def _elapsed(run):
    before = perf_counter()
    result = run()
    return result, perf_counter() - before


def _diff(a, b):
    return float(np.max(np.abs(a - b)))


def _fit_record(result, seconds, mixture):
    return {"success": result.success, "nfev": result.nfev, "message": result.message,
            "at_bounds": result.at_bounds, "sse": result.sse, "loglik": result.loglik,
            "params": asdict(result.params), "seconds": seconds, "mixture_calls": mixture["calls"],
            "mixture_seconds": mixture["seconds"]}


def benchmark(panel, *, device, min_work, seed, repeats, max_nfev, cold_start, market_premiums=False):
    if not market_premiums:
        panel = simulate_premiums(panel, seed)
    prepared = estimate._PreparedPanel(panel)
    start = None if cold_start else _START
    cpu = estimate._merton_time_value
    arg = prepared.strike, prepared.log_strike, prepared.time
    comparisons = {}
    compile_seconds = None
    for label, (params, variance) in _CASES.items():
        args = *arg, np.full_like(prepared.time, variance), params
        expected, cpu_seconds = _elapsed(lambda: cpu(*args))
        # Always exercise the CUDA kernel, including the smallest boundary case.
        with merton_cuda(device=device, min_work=0):
            actual, first_seconds = _elapsed(lambda: estimate._merton_time_value(*args))
            if compile_seconds is None:
                compile_seconds = first_seconds
            cuda_seconds = median(_elapsed(lambda: estimate._merton_time_value(*args))[1] for _ in range(3))
        comparisons[label] = {"params": asdict(params), "integrated_variance": variance,
                              "max_abs_price": _diff(expected[0], actual[0]),
                              "max_abs_dvar": _diff(expected[1], actual[1]),
                              "cpu_seconds": cpu_seconds, "cuda_warm_seconds": cuda_seconds}

    serialized = {"cpu": [], "cuda": []}
    differences = []
    for trial in range(repeats):
        results = {}
        # Alternate order to distribute time-dependent host load across backends.
        for backend in (("cpu", "cuda") if trial % 2 == 0 else ("cuda", "cpu")):
            context = merton_cuda(device=device, min_work=min_work) if backend == "cuda" else nullcontext({})
            with context as dispatch, _time_mixture() as mixture:
                result, seconds = _elapsed(lambda: estimate.fit(
                    panel, "DVJD", start=start, compute_se=False, max_nfev=max_nfev))
            results[backend] = result
            serialized[backend].append({**_fit_record(result, seconds, mixture), "dispatch": dict(dispatch)})
        cpu_fit, cuda_fit = results["cpu"], results["cuda"]
        differences.append({"max_abs_fitted_price": _diff(cpu_fit.fitted, cuda_fit.fitted),
                            "max_abs_daily_variance": _diff(cpu_fit.variance, cuda_fit.variance),
                            "abs_loglik": abs(cpu_fit.loglik - cuda_fit.loglik),
                            "abs_param": {name: abs(value - getattr(cuda_fit.params, name))
                                          for name, value in asdict(cpu_fit.params).items()}})
    passed = (all(row["max_abs_price"] <= 3e-13 and row["max_abs_dvar"] <= 3e-11
                  for row in comparisons.values())
              and all(row["success"] for runs in serialized.values() for row in runs)
              and all(row["dispatch"].get("cuda_calls", 0) > 0 for row in serialized["cuda"])
              and all(row["max_abs_fitted_price"] <= 2e-7 and row["abs_loglik"] <= .001
                      for row in differences))
    summary = {backend: {"median_seconds": median(row["seconds"] for row in runs),
                         "median_mixture_fraction": median(row["mixture_seconds"] / row["seconds"] for row in runs)}
               for backend, runs in serialized.items()}
    return {"passed": passed, "device": device_metadata(device), "case_comparisons": comparisons,
            "nquotes": len(panel.day), "ndays": prepared.ndays, "npoints": len(prepared.time),
            "first_day": str(prepared.days[0]), "last_day": str(prepared.days[-1]),
            "premium_source": "provided market premiums" if market_premiums else "synthetic DVJD premiums",
            "premium_sha256": sha256(panel.premium_over_forward.tobytes()).hexdigest(),
            "seed": None if market_premiums else seed, "max_nfev": max_nfev, "cuda_min_work": min_work,
            "cold_start": cold_start, "truth": None if market_premiums else asdict(_TRUTH),
            "start": asdict(start) if start else None,
            "cuda_first_mixture_seconds_including_setup": compile_seconds,
            "fits": serialized, "fit_differences": differences, "summary": summary,
            "fit_speedup": summary["cpu"]["median_seconds"] / summary["cuda"]["median_seconds"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-trades", type=int)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--min-work", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-nfev", type=int, default=150)
    parser.add_argument("--cold-start", action="store_true", help="Use both public default fit starts")
    parser.add_argument("--market-premiums", action="store_true", help="Use the input panel's premium column")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    geometry = load_panel(args.geometry, args.market_premiums)
    if args.expect_trades is not None and len(geometry.day) != args.expect_trades:
        parser.error(f"Expected {args.expect_trades} geometry rows, got {len(geometry.day)}")
    result = benchmark(geometry, device=args.device, min_work=args.min_work, seed=args.seed,
                       repeats=args.repeats, max_nfev=args.max_nfev, cold_start=args.cold_start,
                       market_premiums=args.market_premiums)
    result["input_file_sha256"] = sha256(args.geometry.read_bytes()).hexdigest()
    names = ("cuda_merton_benchmark.py", "cuda_merton.py", "estimate.py", "pricing.py")
    result["source_sha256"] = {name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                               for name in names}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
