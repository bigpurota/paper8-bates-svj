"""Measure complete SV/SVJD fits with the existing and fused FP64 CUDA backends."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .cuda_benchmark import _compare
from .cuda_estimate import cuda_projection
from .cuda_fourier_surface import cuda_surface
from .cuda_merton import merton_device_metadata
from .cuda_merton_benchmark import load_panel
from .estimate import _PreparedPanel, fit
from .pricing import BatesParams


def _surfaces(prepared):
    variance = prepared.bs_variance
    jump = BatesParams(.34, 1.15, .55, -.1, .6, -.36, .34)
    trials = (replace(jump, lam=0.), jump, replace(jump, sigma_v=.005, rho=.995))
    prices, vegas = [], []
    for params in trials:
        value, vega = prepared.surface(params, variance)
        prices.append(value)
        vegas.append(vega)
    shifted = [replace(jump, lam=jump.lam + shift * 1e-5) for shift in range(-2, 3)]
    score = prepared.weighted_fourier_corrections(shifted, variance, np.ones_like(prepared.time))
    return np.stack(prices), np.stack(vegas), score


def run(panel, *, device, include_cpu):
    prepared = _PreparedPanel(panel)
    fixed_cpu = (*_surfaces(prepared), {})
    payloads, reports = {}, {}
    choices = [("projection_cuda", cuda_projection(device=device)), ("surface_cuda", cuda_surface(device=device))]
    if include_cpu:
        choices.append(("cpu", nullcontext({})))
    for label, context in choices:
        models, fits = {}, {}
        with context as dispatch:
            surfaces = _surfaces(prepared) if label != "cpu" else fixed_cpu[:3]
            for model in ("SV", "SVJD"):
                started = perf_counter()
                result = fit(panel, model, compute_se=False)
                elapsed = perf_counter() - started
                models[model] = result
                fits[model] = {"seconds": elapsed, "nfev": result.nfev, "success": result.success,
                               "loglik": result.loglik, "params": asdict(result.params)}
                print(label, model, f"{elapsed:.3f}s", result.success, flush=True)
        reports[label] = {"fits": fits, "dispatch": dict(dispatch),
                          "fixed_cpu_comparison": _compare(fixed_cpu, (*surfaces, {}))}
        payloads[label] = *surfaces, models
    reference = "cpu" if include_cpu else "projection_cuda"
    compared = {label: _compare(payloads[reference], payloads[label])
                for label in payloads if label != reference}
    speedup = {label: {model: reports[reference]["fits"][model]["seconds"] / result["seconds"]
                       for model, result in reports[label]["fits"].items()}
               for label in compared}
    passed = (all(result["agrees"] for result in compared.values())
              and all(result["fixed_cpu_comparison"]["agrees"] for result in reports.values())
              and reports["surface_cuda"]["dispatch"].get("affine_cuda", 0) > 0)
    return {"passed": passed, "precision": "float64", "device": merton_device_metadata(device),
            "nquotes": len(panel.day), "ndays": prepared.ndays, "npoints": len(prepared.time),
            "first_day": str(prepared.days[0]), "last_day": str(prepared.days[-1]),
            "premium_source": "provided market premiums", "reference": reference,
            "backends": reports, "fit_comparisons": compared, "fit_speedup": speedup}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expect-trades", type=int, default=50593)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--include-cpu", action="store_true", help="Run independent full CPU fits")
    args = parser.parse_args(argv)
    panel = load_panel(args.market_panel, market_premiums=True)
    if len(panel.day) != args.expect_trades:
        parser.error(f"Expected {args.expect_trades} quotes, got {len(panel.day)}")
    result = run(panel, device=args.device, include_cpu=args.include_cpu)
    result["input_file_sha256"] = sha256(args.market_panel.read_bytes()).hexdigest()
    names = ("cuda_fourier_surface_benchmark.py", "cuda_fourier_surface.py", "cuda_estimate.py",
             "estimate.py", "pricing.py")
    result["source_sha256"] = {name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                               for name in names}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
