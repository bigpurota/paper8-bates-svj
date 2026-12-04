"""Record and verify the inputs, timings and outputs of each pipeline stage."""

import argparse
import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "run_manifest.json"
INPUT_PATTERNS = (
    "config.yaml",
    "Makefile",
    "requirements.txt",
    "src/**/*.py",
    "src/**/*.yaml",
    "tests/**/*.py",
    "docs/preregistration/*",
    "docs/presentation/*",
    "data/cache/*.parquet",
    "data/cache/*.json",
    "data/paper_digitized/*",
    "slides/deck.tex",
    "slides/meta.yaml",
)
DOCUMENT_OUTPUTS = (
    "README.md",
    "slides/SPEECH.md",
    "slides/gen/values.tex",
    "slides/gen/replication_table.tex",
    "slides/gen/table1.tex",
    "slides/gen/speech_timing.csv",
)
SLIDE_OUTPUT = "slides/build/deck.pdf"


def run_dir(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError(f"Invalid run ID {run_id!r}")
    return ROOT / "results" / run_id


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_hashes(paths):
    return {path.relative_to(ROOT).as_posix(): sha256(path)
            for path in sorted(set(paths)) if path.is_file()}


def input_hashes():
    return relative_hashes(path for pattern in INPUT_PATTERNS for path in ROOT.glob(pattern))


def stage_outputs(directory, stages):
    paths = [path for path in directory.rglob("*") if not path.name.startswith(".")
             and path.name != MANIFEST]
    if stages.get("docs", {}).get("status") == "success":
        paths.extend(ROOT / path for path in DOCUMENT_OUTPUTS)
    if stages.get("slides", {}).get("status") == "success":
        paths.append(ROOT / SLIDE_OUTPUT)
    return relative_hashes(paths)


def write_manifest(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def compare_hashes(label, expected, actual):
    changed = sorted(name for name in expected.keys() | actual.keys()
                     if expected.get(name) != actual.get(name))
    if changed:
        raise ValueError(f"{label} changed: {', '.join(changed)}")


def verify_preregistration():
    folder = ROOT / "docs/preregistration"
    expected = (folder / "config.sha256").read_text(encoding="utf-8").split()[0]
    if sha256(folder / "config.yaml") != expected:
        raise ValueError("Preregistered config differs from its stored SHA-256")


def verify(run_id, required_stages=()):
    verify_preregistration()
    directory = run_dir(run_id)
    record = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    if record["run_id"] != run_id or record["manifest_version"] != 1:
        raise ValueError(f"Unexpected run ID or manifest version in {directory / MANIFEST}")
    compare_hashes("Inputs", record["input_sha256"], input_hashes())
    compare_hashes("Outputs", record["output_sha256"], stage_outputs(directory, record["stages"]))
    incomplete = sorted(stage for stage in required_stages
                        if record["stages"].get(stage, {}).get("status") != "success")
    if incomplete:
        raise ValueError(f"Run {run_id} has incomplete stages: {', '.join(incomplete)}")
    return record


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_stage(run_id, stage, command):
    directory = run_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST
    with (directory / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify_preregistration()
        inputs = input_hashes()
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            compare_hashes("Inputs (choose a new RUN_ID)", record["input_sha256"], inputs)
        else:
            config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
            record = {
                "manifest_version": 1,
                "run_id": run_id,
                "seed": config["seed"],
                "created_at_utc": timestamp(),
                "input_sha256": inputs,
                "output_sha256": {},
                "stages": {},
            }
        start = time.monotonic()
        details = {"started_at_utc": timestamp(), "status": "running"}
        record["stages"][stage] = details
        write_manifest(path, record)
        try:
            status_code = subprocess.run(command, cwd=ROOT, check=False).returncode
        except BaseException:
            status_code = 1
            raise
        finally:
            details.update(ended_at_utc=timestamp(), elapsed_seconds=round(time.monotonic() - start, 3),
                           exit_code=status_code, status="success" if status_code == 0 else "failed")
            record["output_sha256"] = stage_outputs(directory, record["stages"])
            write_manifest(path, record)
    return status_code if status_code >= 0 else 128 - status_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    stage = actions.add_parser("stage")
    stage.add_argument("run_id")
    stage.add_argument("stage")
    stage.add_argument("command", nargs=argparse.REMAINDER)
    check = actions.add_parser("verify")
    check.add_argument("run_id")
    check.add_argument("--require", action="append", default=[])
    args = parser.parse_args()
    try:
        if args.action == "stage":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                raise ValueError("Stage requires a command")
            return record_stage(args.run_id, args.stage, command)
        record = verify(args.run_id, args.require)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {args.run_id}: {len(record['input_sha256'])} inputs, "
          f"{len(record['output_sha256'])} outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
