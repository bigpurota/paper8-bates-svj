"""Run the frozen historical stages within a server time budget."""

import argparse
from collections.abc import Mapping
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import sleep

from .historical_design import AVAILABILITY_FILE, HISTORICAL_CONFIG, HISTORICAL_LABEL, HISTORICAL_READY, ROOT


EMPIRICAL_STAGES = ("analysis", "jump", "sensitivity")
CUDA_TARGETS = {"analysis": "analysis", "jump": "btc-jump-inference", "jump-null": "btc-jump-inference",
                "sensitivity": "forward-sensitivity"}
AGGREGATES = ("analysis_checks.csv", "table2.csv", "table3.csv", "table4.csv", "table4_stability.csv", "table5.csv",
              "table5_long_series.csv", "paper_vs_us.csv", "paper_vs_us.md", "speech_values.csv")


def now():
    return datetime.now(timezone.utc)


def timestamp(value):
    try:
        value = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Provide an ISO timestamp with UTC offset, such as 2026-12-05T05:00:00Z") from error
    if value.tzinfo is None:
        raise argparse.ArgumentTypeError("The deadline requires a UTC offset")
    return value.astimezone(timezone.utc)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def current_analysis(out, design=HISTORICAL_LABEL):
    manifest = out / "analysis_manifest.json"
    if not manifest.exists():
        return False
    record = read_json(manifest)
    if (record.get("sample_design") != design or not record.get("outputs") or not record.get("input_sha256")
            or any(digest(ROOT / path) != checksum for path, checksum in record["input_sha256"].items())
            or any(digest(out / path) != checksum for path, checksum in record["outputs"].items())):
        raise ValueError(f"Existing analysis inputs or outputs changed. Choose a new run ID for {out}")
    return True


def export_aggregates(out, destination):
    analysis = read_json(out / "analysis_manifest.json")
    tables = [out / name for name in AGGREGATES if name in analysis["outputs"]]
    if any(analysis["outputs"][path.name] != digest(path) for path in tables):
        raise ValueError(f"Aggregate outputs changed after the fit: {out}")
    files = [out / "analysis_manifest.json", *tables]
    provenance = out / "cuda_provenance.json"
    if provenance.exists():
        files.append(provenance)
        files.extend(sorted((out / "cuda_dispatch/analysis").glob("*/*.json")))
    temporary = destination.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz", dereference=True) as archive:
        for path in files:
            archive.add(path, arcname=str(Path(out.name) / path.relative_to(out)))
    temporary.replace(destination)


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    process_status = Path(f"/proc/{pid}/stat")
    if process_status.is_file():
        try:
            return process_status.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False
    return True


def stop_process(process, grace):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        pass
    # A worker can survive even if its parent has already exited.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


class Pipeline:
    def __init__(self, out, deadline, reserve_minutes):
        self.out = out
        self.started = now()
        self.cutoff = deadline - timedelta(minutes=reserve_minutes)
        self.record = {"run_id": out.name, "deadline_utc": deadline.isoformat(), "work_cutoff_utc": self.cutoff.isoformat(),
                       "started_at_utc": self.started.isoformat(), "status": "running", "stages": []}

    def save(self):
        path = self.out / "history_pipeline.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.record, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def wait_for_inputs(self, files, pids):
        while True:
            missing = [str(path) for path in files if not path.is_file()]
            running = [pid for pid in pids if process_alive(pid)]
            if not missing and not running:
                self.record.pop("waiting_for", None)
                self.save()
                return
            if now() >= self.cutoff:
                raise TimeoutError("The work cutoff passed while waiting for archive inputs")
            details = {"missing_files": missing, "upstream_running_pids": running}
            if self.record.get("waiting_for") != details:
                self.record["waiting_for"] = details
                self.save()
                print(f"Waiting for archive inputs: {details}", flush=True)
            sleep(min(20, max(0, (self.cutoff - now()).total_seconds())))

    def stage(self, name: str, module: str, *arguments: object, environment: Mapping[str, str] | None = None) -> None:
        """Run a module before the cutoff and record its terminal status and log path.

        Args:
            name: Stage label for the run record and log filename.
            module: Module name relative to the src package.
            *arguments: Command-line arguments, converted to strings.
            environment: Child environment. Defaults to inheriting the launcher's environment.

        Raises:
            TimeoutError: The shutdown reserve begins before the module finishes.
            ValueError: The module exits with a nonzero status.
            OSError: The log or subprocess cannot be opened, or the record cannot be saved.
            KeyboardInterrupt: The run is interrupted and its child process is stopped.
        """
        if now() >= self.cutoff:
            raise TimeoutError("The stop reserve has begun")
        log = self.out / "logs" / f"{name}-{self.started:%Y%m%dT%H%M%S%f}Z.log"
        command = [sys.executable, "-u", "-m", f"src.{module}", *map(str, arguments)]
        record = {"stage": name, "status": "running", "log": str(log), "started_at_utc": now().isoformat()}
        self.record["stages"].append(record)
        self.save()
        print(f"{name} → {log}", flush=True)
        try:
            with log.open("xb") as output, subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                                            start_new_session=True, env=environment) as process:
                try:
                    code = process.wait(timeout=max(0, (self.cutoff - now()).total_seconds()))
                except subprocess.TimeoutExpired as error:
                    stop_process(process, grace=5)
                    record.update(status="deadline", returncode=process.returncode)
                    raise TimeoutError(f"Stopped {name} for the shutdown reserve") from error
                except KeyboardInterrupt:
                    stop_process(process, grace=5)
                    record.update(status="interrupted", returncode=process.returncode)
                    raise
            record.update(status="completed" if code == 0 else "failed", returncode=code)
            if code:
                raise ValueError(f"{name} exited with code {code}. See {log}")
        except OSError as error:
            if record["status"] == "running":
                record.update(status="failed", error=str(error))
            raise
        finally:
            record["ended_at_utc"] = now().isoformat()
            self.save()


def run_queue(pipeline, args):
    out = pipeline.out
    config = ROOT / HISTORICAL_CONFIG
    cache = args.cache or args.data_dir / "cache/historical"
    if not args.reuse_cache:
        if args.normalize_official:
            pipeline.stage("official-cache", "data_deribit", "--data-dir", args.data_dir,
                           "--start", "2024-11-20", "--end", "2026-12-02", "--dvol-end", "2026-12-03",
                           "--count", 10000, "--allow-partial", "cache")
        evidence = []
        for option, path in (("--unavailable-evidence", args.unavailable_evidence),
                             ("--early-exact-probe", args.early_exact_probe), ("--uwa", args.uwa)):
            if path is not None:
                evidence.extend((option, path))
        scoped_environment = None
        if args.uwa_reader:
            search_path = [str(args.uwa_reader.resolve()), *filter(None, [os.environ.get("PYTHONPATH")])]
            scoped_environment = dict(os.environ) | {"PYTHONPATH": os.pathsep.join(search_path)}
        pipeline.stage("cache", "history_cache", "--data-dir", args.data_dir, "--config", config,
                       "--probe-report", args.probe_report, "--output", cache, *evidence, environment=scoped_environment)
    coverage = read_json(cache / AVAILABILITY_FILE)
    pipeline.record.update(archive_status=coverage["status"], archive_counts=coverage["counts"])
    audit_arguments = ("--config", config, "--cache", cache)
    if args.summary_dir:
        pipeline.stage("source-summary", "history_summary", *audit_arguments, "--out", args.summary_dir / "panels")
        pipeline.stage("source-receipt", "history_receipt", "--data", args.data_dir,
                       "--out", args.summary_dir / "download_requests.jsonl.gz")
    if coverage["status"] not in HISTORICAL_READY:
        audit_inputs = (cache / AVAILABILITY_FILE, ROOT / "src/forward_audit.py", ROOT / "src/panel.py",
                        ROOT / "src/historical_design.py", config.with_name("forward_amendment.yaml"),
                        config.with_name("native_evidence.yaml"))
        snapshot = hashlib.sha256("".join(map(digest, audit_inputs)).encode()).hexdigest()
        preliminary = out / "preliminary" / snapshot[:16]
        pipeline.stage("preliminary-audit", "forward_audit", *audit_arguments, "--allow-partial", "--out-dir", preliminary)
        pipeline.record["status"] = "coverage_unresolved"
        raise ValueError(f"Historical source coverage is unresolved. See {preliminary / 'archive_windows.csv'}")
    audit_dir = out / "forward_audit"
    pipeline.stage("forward-audit", "forward_audit", *audit_arguments, "--out-dir", audit_dir)
    decision = read_json(audit_dir / "manifest.json")["decision"]
    pipeline.record["convention_decision"] = decision
    if decision != "supported":
        pipeline.record["status"] = "convention_unconfirmed"
        raise ValueError(f"Historical pricing convention is {decision}. See {audit_dir / 'checks.csv'}")

    jobs = args.cuda_jobs if args.cuda_validation else args.jobs
    market_arguments = (*audit_arguments, "--simulations-dir", args.simulations, "--jobs", jobs)
    if args.cuda_validation:
        benchmark = read_json(args.cuda_validation)
        speedup = benchmark.get("speedup", {})
        if not (speedup.get("SV", 0) > 1 and speedup.get("SVJD", 0) > 1):
            raise ValueError("The benchmark must show a speedup for both SV and SVJD")
        pipeline.record["cuda"] = {"validation": str(args.cuda_validation), "validation_sha256": digest(args.cuda_validation),
                                   "benchmark_speedup": {name: speedup[name] for name in ("SV", "SVJD")},
                                   "jobs": jobs, "memory_per_process_mib": args.cuda_memory_mib}
    failures = []
    for stage in args.stages:
        if stage == "audit":
            continue
        if stage == "analysis" and current_analysis(out):
            pipeline.record["stages"].append({"stage": stage, "status": "reused"})
            export_aggregates(out, out / "historical_aggregates.tar.gz")
            pipeline.save()
            continue
        stage_arguments = (*market_arguments, "--null-only") if stage == "jump-null" else market_arguments
        try:
            if stage == "comparison":
                if not current_analysis(out):
                    raise ValueError("The two-year comparison requires the historical market analysis to finish first")
                control = ROOT / "results" / args.comparison_run_id
                control_audit = control / "forward_audit"
                original_arguments = ("--config", ROOT / "config.yaml", "--cache", args.data_dir / "cache")
                pipeline.stage("comparison-forward-audit", "forward_audit", *original_arguments, "--out-dir", control_audit)
                if read_json(control_audit / "manifest.json")["decision"] != "supported":
                    raise ValueError("The original-calendar forward audit did not confirm the pricing convention")
                if not current_analysis(control, None):
                    original_fit = (*original_arguments, "--simulations-dir", args.simulations, "--jobs", jobs)
                    if args.cuda_validation:
                        pipeline.stage(stage, "cuda_cli", "--run-id", control.name, "--validation", args.cuda_validation,
                                       "--device", args.cuda_device, "--memory-per-process-mib", args.cuda_memory_mib,
                                       "analysis", *original_fit)
                    else:
                        pipeline.stage(stage, "run_analysis", *original_fit, "--out-dir", control)
                export_aggregates(control, out / "comparison_aggregates.tar.gz")
            elif args.cuda_validation:
                pipeline.stage(stage, "cuda_cli", "--run-id", out.name, "--validation", args.cuda_validation,
                               "--device", args.cuda_device, "--memory-per-process-mib", args.cuda_memory_mib,
                               CUDA_TARGETS[stage], *stage_arguments)
            elif stage == "analysis":
                pipeline.stage(stage, "run_analysis", *stage_arguments, "--out-dir", out)
            elif stage in ("jump", "jump-null"):
                pipeline.stage(stage, "btc_jump_inference", *stage_arguments, "--analysis-dir", out,
                               "--out-dir", out / "btc_jump_inference")
            elif stage == "sensitivity":
                pipeline.stage(stage, "forward_sensitivity", *stage_arguments, "--analysis-dir", out,
                               "--out-dir", out / "forward_sensitivity")
            if stage == "analysis":
                export_aggregates(out, out / "historical_aggregates.tar.gz")
        except TimeoutError:
            raise
        except (OSError, ValueError) as error:
            failures.append(str(error))
    if failures:
        pipeline.record["status"] = "partial"
        raise ValueError("Some empirical stages failed. " + " | ".join(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="New historical run ID, or the same ID to resume identical inputs")
    parser.add_argument("--stop-at", required=True, type=timestamp, help="Server stop deadline, with a UTC offset")
    parser.add_argument("--reserve-minutes", type=float, default=15, help="Time to leave for transfer and server shutdown")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, help="Historical cache location")
    parser.add_argument("--reuse-cache", action="store_true", help="Continue with the already built cache snapshot")
    parser.add_argument("--normalize-official", action="store_true", help="Normalize local Deribit acquisitions before historical cache assembly")
    parser.add_argument("--probe-report", type=Path, default=Path("results/data_audit/history_probe.json"))
    parser.add_argument("--unavailable-evidence", type=Path)
    parser.add_argument("--early-exact-probe", type=Path)
    parser.add_argument("--uwa", type=Path)
    parser.add_argument("--uwa-reader", type=Path, help="Optional Python package directory used only by the archive reader")
    parser.add_argument("--summary-dir", type=Path, help="Write the final source summary and request receipt here")
    parser.add_argument("--wait-file", type=Path, action="append", default=[])
    parser.add_argument("--wait-pid", type=int, action="append", default=[])
    parser.add_argument("--simulations", type=Path, default=Path("results/btc_20261204/simulations"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--cuda-validation", type=Path, help="Use CUDA with a passing benchmark that shows a speedup")
    parser.add_argument("--cuda-jobs", type=int, default=4)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--cuda-memory-mib", type=int, default=4096, help="CuPy memory pool cap per fit process")
    parser.add_argument("--comparison-run-id", help="Separate run ID for the original two-year comparison")
    parser.add_argument("--stages", nargs="+", choices=("audit", "jump-null", "comparison", *EMPIRICAL_STAGES), default=EMPIRICAL_STAGES,
                        help="Selected stages in execution order. Choose only audit to stop before empirical stages")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id):
        parser.error("Use a run ID made from letters, digits, periods, hyphens, or underscores")
    if (args.cuda_validation is not None) != args.run_id.startswith("cuda-"):
        parser.error("Use a run ID beginning with cuda- for CUDA and provide its benchmark validation")
    if "comparison" in args.stages:
        if (not args.comparison_run_id or args.comparison_run_id == args.run_id
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.comparison_run_id)
                or args.comparison_run_id.startswith("cuda-") != bool(args.cuda_validation)):
            parser.error("Provide a separate --comparison-run-id with the same CPU/CUDA mode")
    if min(args.jobs, args.cuda_jobs) < 1 or not 1 <= args.reserve_minutes <= 1440:
        parser.error("Provide a positive worker count and a reserve between 1 and 1440 minutes")
    if args.reuse_cache and any((args.normalize_official, args.unavailable_evidence, args.early_exact_probe, args.uwa)):
        parser.error("Rebuild the cache to incorporate new source evidence")
    if any(pid <= 1 for pid in args.wait_pid):
        parser.error("Upstream process IDs must be greater than 1")
    if len(set(args.stages)) != len(args.stages) or ("audit" in args.stages and len(args.stages) > 1):
        parser.error("List distinct empirical stages, or choose audit alone")
    out = ROOT / "results" / args.run_id
    if (out / "run_manifest.json").exists():
        parser.error("Choose a separate run ID for the historical design")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline(out, args.stop_at, args.reserve_minutes)
    with (out / ".historical_pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"This run already has an active launcher: {out}\n")
        pipeline.save()
        previous_term = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            pipeline.wait_for_inputs(args.wait_file, args.wait_pid)
            run_queue(pipeline, args)
        except (OSError, ValueError, KeyError) as error:
            if pipeline.record["status"] == "running":
                pipeline.record["status"] = "deadline" if isinstance(error, TimeoutError) else "stopped"
            pipeline.record["reason"] = str(error)
            print(error, file=sys.stderr, flush=True)
            return 124 if isinstance(error, TimeoutError) else 1
        except KeyboardInterrupt:
            pipeline.record.update(status="interrupted")
            return 130
        else:
            pipeline.record.update(status="completed")
            return 0
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            pipeline.record["ended_at_utc"] = now().isoformat()
            pipeline.save()


if __name__ == "__main__":
    sys.exit(main())
