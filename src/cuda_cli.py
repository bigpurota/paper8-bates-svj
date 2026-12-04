"""Use a validated FP64 CUDA backend in a separate market run and its workers."""

import argparse
import atexit
import fcntl
from hashlib import sha256
from importlib import import_module
import json
import multiprocessing
import os
from pathlib import Path
import re
from threading import Event, Thread
from time import time_ns

from .cuda_estimate import cuda_projection, device_metadata, source_hashes


_ROOT = Path(__file__).resolve().parents[1]
_WORKER_ENV = "PAPER8_CUDA_WORKER"
_TARGETS = {
    "analysis": ("run_analysis", "."),
    "forward-sensitivity": ("forward_sensitivity", "forward_sensitivity"),
    "btc-jump-inference": ("btc_jump_inference", "btc_jump_inference"),
}
_COUNTERS = ("project_cuda", "project_cpu", "adjoint_cuda", "adjoint_cpu")


def _validated_settings(validation, device):
    evidence = json.loads(validation)
    if (evidence["source"] != "synthetic" or evidence["precision"] != "float64"
            or evidence["source_sha256"] != source_hashes() or evidence["comparison"]["agrees"] is not True):
        raise ValueError("CUDA requires a passing FP64 CPU/CUDA comparison for this source version")
    hardware = evidence["cuda"]
    if any(hardware["dispatch"].get(operation, 0) <= 0 for operation in ("project_cuda", "adjoint_cuda")):
        raise ValueError("The validation must exercise both CUDA operations")
    return dict(device=device, min_work=evidence["min_work"], cache_mib=evidence["cache_mib"]), hardware


def _run_marker(directory, record):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".cuda.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = directory / "cuda_provenance.json"
        if marker.is_file():
            if json.loads(marker.read_bytes()) != record:
                raise ValueError("CUDA provenance changed. Choose a new CUDA run ID.")
            return
        temporary = marker.with_suffix(".tmp")
        available = {"simulations", "forward_audit", "timeseries", "constrained_recovery", ".stage.lock",
                     "run_manifest.json", ".cuda.lock", temporary.name, "history_pipeline.json", "logs",
                     ".historical_pipeline.lock", "preliminary"}
        if any(path.name not in available for path in directory.iterdir()):
            raise ValueError("The CUDA run directory already contains previous empirical results")
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(marker)


def _limit_memory(memory_mib, processes=None):
    if memory_mib is None:
        return
    import cupy

    per_process = memory_mib * 2**20
    if processes is not None:
        free_bytes, _ = cupy.cuda.runtime.memGetInfo()
        if per_process * processes > free_bytes * 0.8:
            raise ValueError(f"GPU workers request {memory_mib * processes} MiB across {processes} processes. "
                             f"Only {free_bytes // 2**20} MiB is free. Reduce --jobs or the per-process cap.")
    cupy.get_default_memory_pool().set_limit(size=per_process)


def _dispatch_log(stats, directory):
    stop = Event()
    path = directory / f"{os.getpid()}.json"
    temporary = path.with_suffix(".tmp")

    def report(completed):
        values = {key: stats[key] for key in _COUNTERS}
        temporary.write_text(json.dumps({"pid": os.getpid(), "process_finished": completed,
                                         "dispatch": values}) + "\n", encoding="utf-8")
        temporary.replace(path)

    def sample():
        while not stop.wait(15):
            report(False)

    report(False)
    thread = Thread(target=sample, daemon=True)
    thread.start()

    def finish():
        stop.set()
        thread.join()
        report(True)

    return finish


def _activate_worker():
    record = json.loads(os.environ[_WORKER_ENV])
    context = cuda_projection(**record["settings"])
    stats = context.__enter__()
    _limit_memory(record["memory_mib"])
    atexit.register(context.__exit__, None, None, None)
    atexit.register(_dispatch_log(stats, Path(record["telemetry"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="dedicated output directory with a cuda- prefix")
    parser.add_argument("--validation", required=True, type=Path, help="passing CPU/CUDA benchmark JSON")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--memory-per-process-mib", type=int, help="CuPy memory pool cap per fit process")
    parser.add_argument("target", choices=_TARGETS)
    parser.add_argument("target_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cuda-[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("use a dedicated RUN_ID beginning with cuda-")
    if any(arg.startswith("--out") for arg in args.target_args):
        parser.error("the CUDA run ID determines --out-dir")
    if args.memory_per_process_mib is not None and args.memory_per_process_mib < 256:
        parser.error("A per-process GPU memory cap needs at least 256 MiB")
    run_root = _ROOT / "results" / args.run_id
    module, subdirectory = _TARGETS[args.target]
    target_args = args.target_args + ["--out-dir", str(run_root / subdirectory)]
    if subdirectory != "." and not any(arg.startswith("--analysis-dir") for arg in target_args):
        target_args += ["--analysis-dir", str(run_root)]
    try:
        validation = args.validation.read_bytes()
        settings, hardware = _validated_settings(validation, args.device)
        multiprocessing.set_start_method("spawn")
        with cuda_projection(**settings) as dispatch:
            stage_parser = argparse.ArgumentParser(add_help=False)
            stage_parser.add_argument("--jobs", type=int, default=1)
            workers = stage_parser.parse_known_args(target_args)[0].jobs
            processes = workers + 1 if workers > 1 else 1
            _limit_memory(args.memory_per_process_mib, processes)
            actual = device_metadata(args.device)
            if any(hardware.get(key) != value for key, value in actual.items()):
                raise ValueError("The CUDA device or runtime differs from the benchmark")
            _run_marker(run_root, {"precision": "float64", "settings": settings, "hardware": actual,
                                   "memory_per_process_mib": args.memory_per_process_mib, "jobs": workers,
                                   "benchmark_speedup": json.loads(validation).get("speedup", {}),
                                   "validation_sha256": sha256(validation).hexdigest(),
                                   "source_sha256": source_hashes()})
            telemetry = run_root / "cuda_dispatch" / args.target / str(time_ns())
            telemetry.mkdir(parents=True)
            finish = _dispatch_log(dispatch, telemetry)
            os.environ[_WORKER_ENV] = json.dumps({"settings": settings, "telemetry": str(telemetry),
                                                 "memory_mib": args.memory_per_process_mib})
            try:
                status = import_module(f".{module}", __package__).main(target_args)
            finally:
                os.environ.pop(_WORKER_ENV)
                finish()
                print(f"CUDA dispatch in parent process: {dict(dispatch)}", flush=True)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"CUDA run: {error}\n")
    return status


if __name__ == "__mp_main__" and _WORKER_ENV in os.environ:
    _activate_worker()
elif __name__ == "__main__":
    raise SystemExit(main())
