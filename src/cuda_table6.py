"""Validate and run stock Table 6 with optional FP64 device inversion for bootstrap refits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from . import returns_test as wp3
from .cuda_estimate import device_metadata
from .cuda_returns_density import cuda_return_density


FIT_NAMES = ("SV", "SVJD", "SVJD_option_marks", "delta_equals_options", "unbiased", "no_information")
LOG_LIKELIHOOD_ATOL = 1e-5
LR_ATOL = 2e-5
_DESIGN = None


def _digest(data):
    return sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _load(args):
    paths = (args.returns, args.variance, args.option_params, args.config)
    matched = wp3.attach_variance(wp3._read_frame(args.returns), wp3._read_frame(args.variance))
    inputs = tuple(matched[key].to_numpy() for key in ("log_return", "dt", "variance"))
    initial = wp3.ReturnModel(**yaml.safe_load(args.option_params.read_text()))
    config = yaml.safe_load(args.config.read_text())
    design = {"seed": config["seed"], "repetitions": config["simulation"]["time_series_repetitions"],
              "nodes": args.nodes, "fixed_beta": args.fixed_beta, "n_weeks": len(matched),
              "predictor_timing": "verified" if {"available_at", "timestamp_utc_start"} <= set(matched)
              else "contemporaneous_unverified",
              "first_origin": str(matched.date_start.min()), "last_endpoint": str(matched.date_end.max()),
              "input_sha256": {path.name: _digest(path.read_bytes()) for path in paths}}
    names = ("cuda_table6.py", "cuda_returns_density.py", "cuda_estimate.py", "returns_test.py", "pricing.py")
    design["source_sha256"] = {name: _digest((Path(__file__).parent / name).read_bytes()) for name in names}
    return inputs, initial, design


def _fit_record(result):
    null, full, target, constraints = result
    fits = dict(zip(FIT_NAMES[:3], (null, full, target))) | constraints
    lrs = {"no_jumps_free_marks": wp3._lr(full, null), "no_jumps_option_marks": wp3._lr(target, null)}
    lrs.update({name: wp3._lr(full, fit) for name, fit in constraints.items()})
    return {"fits": {name: asdict(fits[name]) for name in FIT_NAMES}, "lr": lrs}


def _unpack(record):
    fits = {name: wp3.Fit(wp3.ReturnModel(**fit["model"]), fit["loglik"], fit["success"])
            for name, fit in record["fits"].items()}
    return *(fits[name] for name in FIT_NAMES[:3]), {name: fits[name] for name in FIT_NAMES[3:]}


def _fit(r, t, proxy, initial, design, device=None, *, observed=False):
    context = cuda_return_density(device=device) if device is not None else nullcontext({})
    started = perf_counter()
    try:
        with context as dispatch:
            common = {"beta": initial.beta} if design["fixed_beta"] else {}
            result = _fit_record(wp3._fit_table6_models(r, t, proxy, initial, common, design["nodes"]))
            if observed:
                gaps = {}
                for name, row in result["fits"].items():
                    model = wp3.ReturnModel(**row["model"])
                    pdf = wp3.fourier_density(r, t, model.variance(proxy), model, nodes=design["nodes"] * 2)
                    gaps[name] = abs(float(np.log(pdf).sum()) - row["loglik"]) if np.all(pdf > 0) else None
                result["refined_loglik_abs_change"] = gaps
        return {**result, "success": True, "elapsed_seconds": perf_counter() - started, "dispatch": dict(dispatch)}
    except (ValueError, ArithmeticError, RuntimeError) as error:
        return {"success": False, "elapsed_seconds": perf_counter() - started,
                "error": f"{type(error).__name__}: {error}"}


def _compare(cpu, gpu, *, observed):
    if not (cpu["success"] and gpu["success"]):
        return {"passed": False, "cpu_error": cpu.get("error"), "cuda_error": gpu.get("error")}
    errors = {}
    for name in FIT_NAMES:
        a, b = cpu["fits"][name], gpu["fits"][name]
        errors[name] = {"cpu_success": a["success"], "cuda_success": b["success"],
                        "abs_loglik": abs(a["loglik"] - b["loglik"]),
                        "parameter_abs_diff": {k: abs(value - b["model"][k]) for k, value in a["model"].items()}}
    lr = {name: abs(value - gpu["lr"][name]) for name, value in cpu["lr"].items()}
    refined = {name: run["refined_loglik_abs_change"] for name, run in (("cpu", cpu), ("cuda", gpu))} if observed else {}
    passed = (all(e["cpu_success"] and e["cuda_success"] and e["abs_loglik"] <= LOG_LIKELIHOOD_ATOL
                  for e in errors.values()) and max(lr.values()) <= LR_ATOL
              and all(value is not None and value <= .05 for gaps in refined.values() for value in gaps.values())
              and gpu["dispatch"].get("cuda_calls", 0) > 0)
    return {"passed": passed, "fit_errors": errors, "abs_lr_errors": lr, "refined_loglik_abs_change": refined}


def _rng(design):
    return np.random.default_rng(np.random.SeedSequence(design["seed"]).spawn(3)[2])


def _draws(t, proxy, null, design):
    # Construct the originally registered shape in one call. Generating only
    # the prefix would change the RNG consumption of the CIR and jump arrays.
    v0 = np.broadcast_to(null.variance(proxy), (design["repetitions"], len(proxy)))
    return wp3.simulate_returns(null, v0, t, _rng(design), steps=64)[0]


def _public_case(label, cpu, gpu, observed):
    return {"case": label, "cpu_elapsed_seconds": cpu["elapsed_seconds"],
            "cuda_elapsed_seconds": gpu["elapsed_seconds"],
            "cuda_dispatch": gpu.get("dispatch", {}), "cpu_lr": cpu.get("lr"), "cuda_lr": gpu.get("lr"),
            **_compare(cpu, gpu, observed=observed)}


def validate(inputs, initial, design, out, device, draws):
    r, t, proxy = inputs
    cpu = _fit(r, t, proxy, initial, design, observed=True)
    print(f"Observed CPU {cpu['elapsed_seconds']:.2f}s success={cpu['success']}", flush=True)
    gpu = _fit(r, t, proxy, initial, design, device, observed=True)
    print(f"Observed CUDA {gpu['elapsed_seconds']:.2f}s success={gpu['success']}", flush=True)
    cases = [_public_case("observed", cpu, gpu, True)]
    if cases[0]["passed"]:
        null, *_ = _unpack(cpu)
        for i, draw in enumerate(_draws(t, proxy, null.model, design)[:draws], start=1):
            ref = _fit(draw, t, proxy, initial, design)
            alt = _fit(draw, t, proxy, initial, design, device)
            cases.append(_public_case(f"bootstrap_{i:03d}", ref, alt, False))
            print(f"Bootstrap {i}: CPU {ref['elapsed_seconds']:.2f}s, CUDA {alt['elapsed_seconds']:.2f}s, "
                  f"pass={cases[-1]['passed']}", flush=True)
    passed = len(cases) == draws + 1 and all(case["passed"] for case in cases)
    report = {"passed": passed, "precision": "float64", "device": device_metadata(device), "design": design,
              "loglik_atol": LOG_LIKELIHOOD_ATOL, "lr_atol": LR_ATOL, "cases": cases,
              "observed_cpu_sha256": _digest(_json_bytes(cpu))}
    _write(out / "observed_cpu.json", cpu)
    _write(out / "table6_fp64_validation.json", report)
    return 0 if passed else 1


def _initializer(t, proxy, initial, design, device):
    global _DESIGN
    _DESIGN = t, proxy, initial, design, device


def _worker(draw):
    return _fit(draw, *_DESIGN)


def production(inputs, initial, design, out, device, validation_dir, jobs):
    if (out / "table6_fp64_validation.json").exists():
        raise ValueError("Use a separate run ID for production")
    validation = validation_dir / "table6_fp64_validation.json"
    evidence = json.loads(validation.read_bytes())
    observed_bytes = (validation_dir / "observed_cpu.json").read_bytes()
    if (evidence["passed"] is not True or evidence["precision"] != "float64" or evidence["design"] != design
            or evidence["device"] != device_metadata(device) or evidence["loglik_atol"] != LOG_LIKELIHOOD_ATOL
            or evidence["lr_atol"] != LR_ATOL or len(evidence["cases"]) < 3
            or not all(case["passed"] for case in evidence["cases"])
            or evidence["observed_cpu_sha256"] != _digest(observed_bytes)):
        raise ValueError("A passing paired FP64 validation on this device, source and design is required")
    observed_cpu = json.loads(observed_bytes)
    null, *_ = _unpack(observed_cpu)
    r, t, proxy = inputs
    draws = _draws(t, proxy, null.model, design)
    key = {"validation_sha256": _digest(validation.read_bytes()), "observed_cpu_sha256": _digest(observed_bytes)}
    checkpoints = out / ".checkpoints"
    checkpoints.mkdir(exist_ok=True)
    entries = {}
    pending = {}
    for index, draw in enumerate(draws, start=1):
        path = checkpoints / f"draw_{index:03d}.json"
        draw_hash = _digest(draw.tobytes())
        marker = {**key, "index": index, "draw_sha256": draw_hash}
        if path.exists():
            entry = json.loads(path.read_bytes())
            if entry["marker"] != marker or entry["result_sha256"] != _digest(_json_bytes(entry["result"])):
                raise ValueError(f"Invalid Table 6 checkpoint {path}")
            entries[index] = entry["result"]
        else:
            pending[index] = (path, draw, marker)
    started = perf_counter()
    failures = []
    print(f"Starting Table 6 on {jobs} CUDA worker(s), {len(entries)} validated prior draws", flush=True)
    if pending:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=context, initializer=_initializer,
                                 initargs=(t, proxy, initial, design, device)) as executor:
            tasks = {executor.submit(_worker, draw): index for index, (_, draw, _) in pending.items()}
            for task in as_completed(tasks):
                index = tasks[task]
                path, draw, marker = pending[index]
                result = task.result()
                if not result["success"]:
                    # Preserve a valid stock fit if the GPU optimizer failed at this draw.
                    cuda_error = result["error"]
                    result = {**_fit(draw, t, proxy, initial, design), "cuda_error": cuda_error, "cpu_retry": True}
                if not result["success"]:
                    failures.append({"index": index, **result})
                    _write(out / "table6_draw_failures.json", failures)
                    continue
                _write(path, {"marker": marker, "result": result, "result_sha256": _digest(_json_bytes(result))})
                entries[index] = result
                print(f"Table 6 checkpoint {len(entries)}/{len(draws)}: draw {index}, "
                      f"LR {result['lr']['no_jumps_free_marks']:.8g}", flush=True)
    if failures:
        raise ArithmeticError(f"{len(failures)} Table 6 draw(s) failed both optimizers. Check the failure file.")

    def replay(r_observed, *_args):
        call = next(calls)
        expected = r if call == 0 else draws[call - 1]
        if not np.array_equal(expected, r_observed):
            raise ValueError(f"Stock Table 6 replay differs in draw {call}")
        return _unpack(observed_cpu if call == 0 else entries[call])

    # Generate the final tables with the stock implementation and verify the
    # observed inputs, recorded bootstrap design and exact draw order on replay.
    calls = iter(range(len(draws) + 1))
    original = wp3._fit_table6_models
    wp3._fit_table6_models = replay
    try:
        tables = wp3.table6(r, t, proxy, initial, repetitions=len(draws), rng=_rng(design),
                            nodes=design["nodes"], fixed_beta=design["fixed_beta"])
    finally:
        wp3._fit_table6_models = original
    outputs = {}
    for name, table in zip(("table6_fits", "table6_tests", "table6_bootstrap"), tables):
        destination = out / f"{name}.csv"
        temporary = destination.with_suffix(".tmp")
        table.assign(predictor_timing=design["predictor_timing"]).to_csv(temporary, index=False)
        temporary.replace(destination)
        outputs[destination.name] = _digest(destination.read_bytes())
    _write(out / "table6_cuda_manifest.json", {**key, **design, "precision": "float64", "jobs": jobs,
                                             "device": evidence["device"], "outputs": outputs,
                                             "elapsed_seconds_this_run": perf_counter() - started,
                                             "cpu_retry_count": sum(r.get("cpu_retry", False) for r in entries.values())})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "production"))
    for flag in ("returns", "variance", "option-params", "config", "out-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--nodes", type=int, default=192)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--validation-draws", type=int, default=3)
    parser.add_argument("--fixed-beta", action="store_true")
    args = parser.parse_args(argv)
    inputs, initial, design = _load(args)
    if not 2 <= args.validation_draws <= design["repetitions"] or args.nodes < 32 or args.jobs < 1:
        parser.error("Require valid quadrature order, worker count and at least two validation draws")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".table6.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "validate":
            return validate(inputs, initial, design, args.out_dir, args.device, args.validation_draws)
        if args.validation_dir is None:
            parser.error("Production requires --validation-dir")
        return production(inputs, initial, design, args.out_dir, args.device, args.validation_dir, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
