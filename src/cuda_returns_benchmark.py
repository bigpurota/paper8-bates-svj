"""Compare stock CPU and FP64 CUDA Table 6 density evaluations and one null fit."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import yaml

from . import returns_test as wp3
from .cuda_estimate import device_metadata
from .cuda_returns_density import cuda_return_density


def benchmark(matched, model, *, device, repeats):
    r, t, proxy = (matched[name].to_numpy() for name in ("log_return", "dt", "variance"))
    trial_models = (replace(model, lam=0.), model, replace(model, beta=.005, cv=-.75),
                    replace(model, beta=75., cv=.75, cv0=.015, cv1=.65),
                    replace(model, lam=.05, kbar=-.4, delta=.25), replace(model, lam=24., kbar=.2, delta=.45))
    trials = [(trial, nodes) for trial in trial_models for nodes in (192, 384)]
    measurements, errors, fitted = {"cpu": [], "cuda": []}, [], {}

    def density(trial, nodes):
        return wp3.fourier_density(r, t, trial.variance(proxy), trial, nodes=nodes)

    with cuda_return_density(device=device):
        started = perf_counter()
        density(*trials[0])
        cuda_first_seconds = perf_counter() - started

    for iteration in range(repeats):
        values = {}
        trial, nodes = trials[iteration % len(trials)]
        backends = ("cpu", "cuda") if iteration % 2 == 0 else ("cuda", "cpu")
        for backend in backends:
            context = cuda_return_density(device=device) if backend == "cuda" else nullcontext()
            with context:
                # Warm the quadrature transfer before taking steady-state timing.
                density(trial, nodes)
                started = perf_counter()
                values[backend] = density(trial, nodes)
                measurements[backend].append((nodes, perf_counter() - started))
        cpu, cuda = values["cpu"], values["cuda"]
        log_error = np.log(np.maximum(cpu, 1e-13)) - np.log(np.maximum(cuda, 1e-13))
        errors.append({"trial": iteration % len(trials), "nodes": nodes,
                       "max_pdf_abs": float(np.max(np.abs(cpu - cuda))),
                       "max_clipped_log_pdf_abs": float(np.max(np.abs(log_error))),
                       "abs_clipped_loglik": float(abs(log_error.sum()))})

    for backend in ("cpu", "cuda"):
        context = cuda_return_density(device=device) if backend == "cuda" else nullcontext({})
        with context as dispatch:
            started = perf_counter()
            fit = wp3.fit_conditional(r, t, proxy, model, fixed={"lam": 0.}, nodes=192)
            elapsed = perf_counter() - started
        fitted[backend] = dict(seconds=elapsed, success=fit.success, loglik=fit.loglik, dispatch=dict(dispatch))
    max_density = max(row["max_pdf_abs"] for row in errors)
    max_ll = max(row["abs_clipped_loglik"] for row in errors)
    fit_ll_error = abs(fitted["cpu"]["loglik"] - fitted["cuda"]["loglik"])
    passed = (max_density <= 3e-10 and max_ll <= 1e-5 and fit_ll_error <= 1e-5
              and all(row["success"] for row in fitted.values())
              and fitted["cuda"]["dispatch"].get("cuda_calls", 0) > 0)
    elapsed = {backend: {str(nodes): median(t for n, t in items if n == nodes) for nodes in (192, 384)}
               for backend, items in measurements.items()}
    return {"passed_fp64_equivalence": passed, "precision": "float64", "device": device_metadata(device),
            "n_weeks_matched": len(r), "trial_count": len(trials), "trial_repeats": repeats,
            "start_date": str(matched.date_start.min()), "end_date": str(matched.date_end.max()),
            "cuda_first_density_seconds": cuda_first_seconds, "per_evaluation_seconds": elapsed,
            "likelihood_speedup_by_nodes": {nodes: elapsed["cpu"][nodes] / elapsed["cuda"][nodes]
                                            for nodes in elapsed["cpu"]},
            "density_comparisons": errors, "null_fit": fitted, "null_fit_abs_loglik_error": fit_ll_error,
            "null_fit_speedup": fitted["cpu"]["seconds"] / fitted["cuda"]["seconds"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns", type=Path, required=True)
    parser.add_argument("--variance", type=Path, required=True)
    parser.add_argument("--option-params", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=48)
    args = parser.parse_args(argv)
    if args.repeats < 12:
        parser.error("--repeats must cover the 12 quadrature/model pairs")
    matched = wp3.attach_variance(wp3._read_frame(args.returns), wp3._read_frame(args.variance))
    model = wp3.ReturnModel(**yaml.safe_load(args.option_params.read_text()))
    result = benchmark(matched, model, device=args.device, repeats=args.repeats)
    result["input_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest()
                              for p in (args.returns, args.variance, args.option_params)}
    names = ("returns_test.py", "pricing.py", "cuda_returns_density.py", "cuda_returns_benchmark.py")
    result["source_sha256"] = {name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in names}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "density_comparisons"}), flush=True)
    return 0 if result["passed_fp64_equivalence"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
