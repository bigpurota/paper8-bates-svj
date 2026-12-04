"""Run the stock CPU Table 6 refits in parallel, with exact draw replay and checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np

from . import cuda_table6 as reference
from . import returns_test as wp3


def _check_references(records, cases):
    for index, result in enumerate(records, start=1):
        case = cases[index]
        if case["case"] != f"bootstrap_{index:03d}" or case["cpu_lr"] is None:
            raise ArithmeticError(f"Stock CPU reference draw {index} failed: {case.get('cpu_error')}")
        if not result["success"] or result["lr"] != case["cpu_lr"]:
            detail = result.get("error") if not result["success"] else {"expected": case["cpu_lr"], "actual": result["lr"]}
            raise ArithmeticError(f"Stock CPU parallel replay differs for reference draw {index}: {detail}")


def _replay_stock(r, t, proxy, initial, design, draws, observed, completed):
    calls = iter(range(len(draws) + 1))

    def replay(returns, *_args):
        number = next(calls)
        expected = r if number == 0 else draws[number - 1]
        if not np.array_equal(expected, returns):
            raise ValueError(f"Stock draw {number} differs from its stored bootstrap input")
        return reference._unpack(observed if number == 0 else completed[number])

    original = wp3._fit_table6_models
    wp3._fit_table6_models = replay
    try:
        return wp3.table6(r, t, proxy, initial, repetitions=len(draws), rng=reference._rng(design),
                          nodes=design["nodes"], fixed_beta=design["fixed_beta"])
    finally:
        wp3._fit_table6_models = original


def run(inputs, initial, design, reference_dir, out, jobs):
    receipt = (reference_dir / "table6_fp64_validation.json").read_bytes()
    proof = json.loads(receipt)
    obs = (reference_dir / "observed_cpu.json").read_bytes()
    if (design != proof["design"] or len(proof["cases"]) != 4
            or proof["observed_cpu_sha256"] != reference._digest(obs)):
        raise ValueError("An exact observed CPU fit and three stock CPU reference draws are required")
    observed = json.loads(obs)
    if not observed["success"]:
        raise ArithmeticError(f"Stock CPU observed fit failed: {observed.get('error')}")
    for index, case in enumerate(proof["cases"][1:], start=1):
        if case["cpu_lr"] is None:
            raise ArithmeticError(f"Stock CPU reference draw {index} failed: {case.get('cpu_error')}")
    null, *_ = reference._unpack(observed)
    r, t, proxy = inputs
    draws = reference._draws(t, proxy, null.model, design)
    started = perf_counter()
    base = {"validation_sha256": reference._digest(receipt), "observed_cpu_sha256": reference._digest(obs),
            "cpu_runner_sha256": reference._digest(Path(__file__).read_bytes())}
    directory = out / ".checkpoints"
    directory.mkdir(exist_ok=True)
    pending, completed = {}, {}
    for index, draw in enumerate(draws, start=1):
        path = directory / f"draw_{index:03d}.json"
        marker = {**base, "index": index, "draw_sha256": reference._digest(draw.tobytes())}
        if path.exists():
            entry = json.loads(path.read_bytes())
            if entry["marker"] != marker or entry["result_sha256"] != reference._digest(reference._json_bytes(entry["result"])):
                raise ValueError(f"Invalid CPU Table 6 checkpoint {path}")
            completed[index] = entry["result"]
        else:
            pending[index] = path, draw, marker

    def record(index, result):
        if not result["success"]:
            failures.append({"index": index, **result})
            reference._write(out / "table6_draw_failures.json", failures)
            print(f"Stock CPU Table 6 draw {index} failed: {result['error']}", flush=True)
            return
        path, _, marker = pending[index]
        reference._write(path, {"marker": marker, "result": result,
                                "result_sha256": reference._digest(reference._json_bytes(result))})
        completed[index] = result
        print(f"Stock CPU Table 6 checkpoint {len(completed)}/{len(draws)}: draw {index}, "
              f"LR {result['lr']['no_jumps_free_marks']:.8g}", flush=True)

    failures = []
    ref_indices = range(1, 4)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                             initializer=reference._initializer, initargs=(t, proxy, initial, design, None)) as executor:
        tasks = {i: executor.submit(reference._worker, pending[i][1]) for i in ref_indices if i in pending}
        prefix = [completed[i] if i in completed else tasks[i].result() for i in ref_indices]
        _check_references(prefix, proof["cases"])
        for i, result in zip(ref_indices, prefix):
            if i in pending:
                record(i, result)
        reference._write(out / "table6_cpu_reference_replay.json",
                         {**base, "n_reference_draws": len(prefix), "bitwise_identical_lrs": True,
                          "reference_lrs": [row["lr"] for row in prefix], "design": design})
        print(f"Stock CPU accepted three exact reference LR vectors, using {jobs} workers", flush=True)
        futures = {executor.submit(reference._worker, draw): index for index, (_, draw, _) in pending.items()
                   if index not in completed}
        for task in as_completed(futures):
            record(futures[task], task.result())
    if failures:
        raise ArithmeticError(f"{len(failures)} stock CPU Table 6 draw(s) failed. No p-values were produced.")

    tables = _replay_stock(r, t, proxy, initial, design, draws, observed, completed)
    outputs = {}
    for name, table in zip(("table6_fits", "table6_tests", "table6_bootstrap"), tables):
        path = out / f"{name}.csv"
        temp = path.with_suffix(".tmp")
        table.assign(predictor_timing=design["predictor_timing"]).to_csv(temp, index=False)
        temp.replace(path)
        outputs[path.name] = reference._digest(path.read_bytes())
    reference._write(out / "table6_cpu_manifest.json", {**base, **design, "backend": "stock_cpu_parallel", "jobs": jobs,
                                                     "outputs": outputs, "elapsed_seconds_this_run": perf_counter() - started})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("returns", "variance", "option-params", "config", "out-dir", "validation-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=192)
    parser.add_argument("--fixed-beta", action="store_true")
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    inputs, initial, design = reference._load(args)
    if design["repetitions"] < 3:
        parser.error("The stock CPU replay requires at least three registered draws")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".table6.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(inputs, initial, design, args.validation_dir, args.out_dir, args.jobs)


if __name__ == "__main__":
    main()
