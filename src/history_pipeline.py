"""Run the frozen historical stages within a server time budget."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .historical_design import AVAILABILITY_FILE, HISTORICAL_CONFIG, HISTORICAL_LABEL, HISTORICAL_READY, ROOT


EMPIRICAL_STAGES = ("analysis", "jump", "sensitivity")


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


def current_analysis(out):
    manifest = out / "analysis_manifest.json"
    if not manifest.exists():
        return False
    record = read_json(manifest)
    if (record.get("sample_design") != HISTORICAL_LABEL or not record.get("outputs") or not record.get("input_sha256")
            or any(digest(ROOT / path) != checksum for path, checksum in record["input_sha256"].items())
            or any(digest(out / path) != checksum for path, checksum in record["outputs"].items())):
        raise ValueError(f"Existing analysis inputs or outputs changed. Choose a new run ID for {out}")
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

    def stage(self, name, module, *arguments):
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
                                                            start_new_session=True) as process:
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
        finally:
            record["ended_at_utc"] = now().isoformat()
            self.save()


def run_queue(pipeline, args):
    out = pipeline.out
    config = ROOT / HISTORICAL_CONFIG
    cache = args.cache or args.data_dir / "cache/historical"
    if not args.reuse_cache:
        evidence = ["--unavailable-evidence", args.unavailable_evidence] if args.unavailable_evidence else []
        pipeline.stage("cache", "history_cache", "--data-dir", args.data_dir, "--config", config,
                       "--probe-report", args.probe_report, "--output", cache, *evidence)
    coverage = read_json(cache / AVAILABILITY_FILE)
    pipeline.record.update(archive_status=coverage["status"], archive_counts=coverage["counts"])
    audit_arguments = ("--config", config, "--cache", cache)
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

    market_arguments = (*audit_arguments, "--simulations-dir", args.simulations, "--jobs", args.jobs)
    for stage in args.stages:
        if stage == "analysis":
            if current_analysis(out):
                pipeline.record["stages"].append({"stage": stage, "status": "reused"})
                pipeline.save()
            else:
                pipeline.stage(stage, "run_analysis", *market_arguments, "--out-dir", out)
        elif stage == "jump":
            pipeline.stage(stage, "btc_jump_inference", *market_arguments, "--analysis-dir", out,
                           "--out-dir", out / "btc_jump_inference")
        elif stage == "sensitivity":
            pipeline.stage(stage, "forward_sensitivity", *market_arguments, "--analysis-dir", out,
                           "--out-dir", out / "forward_sensitivity")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="New historical run ID, or the same ID to resume identical inputs")
    parser.add_argument("--stop-at", required=True, type=timestamp, help="Server stop deadline, with a UTC offset")
    parser.add_argument("--reserve-minutes", type=float, default=15, help="Time to leave for transfer and server shutdown")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, help="Historical cache location")
    parser.add_argument("--reuse-cache", action="store_true", help="Continue with the already built cache snapshot")
    parser.add_argument("--probe-report", type=Path, default=Path("results/data_audit/history_probe.json"))
    parser.add_argument("--unavailable-evidence", type=Path)
    parser.add_argument("--simulations", type=Path, default=Path("results/btc_20261204/simulations"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--stages", nargs="+", choices=("audit", *EMPIRICAL_STAGES), default=EMPIRICAL_STAGES,
                        help="Selected stages in execution order. Choose only audit to stop before empirical stages")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("Use a run ID made from letters, digits, hyphens, or underscores")
    if args.jobs < 1 or not 1 <= args.reserve_minutes <= 1440:
        parser.error("Provide a positive worker count and a reserve between 1 and 1440 minutes")
    if args.reuse_cache and args.unavailable_evidence:
        parser.error("Rebuild the cache to incorporate new source evidence")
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
