"""Record and verify the inputs, timings and outputs of each pipeline stage."""

import argparse
from collections.abc import Sequence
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
ARCHIVED_SIMULATIONS = ("simulations_first_run", "simulations")
STAGE_DEPENDENCIES = {
    "data": (),
    "audit": ("data",),
    "forward_audit": ("audit",),
    "tests": (),
    "pricing": (),
    "sims": (),
    "constrained_recovery": (),
    "timeseries": (),
    "run": ("forward_audit", "tests", "pricing", "sims"),
    "btc_jump_inference": ("run",),
    "btc_returns": ("run",),
    "sensitivity": ("run", "constrained_recovery", "btc_jump_inference"),
    "upgrades": ("run", "timeseries"),
    "docs": ("upgrades", "sensitivity", "btc_returns", "constrained_recovery", "btc_jump_inference"),
    "slides": ("docs",),
}
RELEASE_STAGES = tuple(STAGE_DEPENDENCIES)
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
    *(f"results/{name}/*.{extension}" for name in ARCHIVED_SIMULATIONS for extension in ("csv", "json")),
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
    if run_id in ARCHIVED_SIMULATIONS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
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


def disk_outputs(directory):
    paths = [path for path in directory.rglob("*") if path.parent != directory or path.name != MANIFEST]
    paths = [path for path in paths if not any(part.startswith(".") for part in path.relative_to(directory).parts)]
    return relative_hashes([*paths, *(ROOT / name for name in DOCUMENT_OUTPUTS), ROOT / SLIDE_OUTPUT])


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
    original = folder / "config.yaml"
    active = folder / "config_pre_btc.yaml"
    original_digest = verify_frozen_config(original)
    runtime_digest = sha256(ROOT / "config.yaml")
    amended = active.exists() or active.with_suffix(".sha256").exists() or runtime_digest != original_digest
    allowed_digest = verify_frozen_config(active) if amended else original_digest
    if runtime_digest != allowed_digest:
        raise ValueError("Active config.yaml differs from the frozen preregistration")


def verify_frozen_config(path):
    fields = path.with_suffix(".sha256").read_text(encoding="utf-8").split()
    if not fields or not re.fullmatch(r"[0-9a-f]{64}", fields[0]) or sha256(path) != fields[0]:
        raise ValueError(f"{path.name} differs from its stored preregistration SHA-256")
    return fields[0]


def read_record(path, run_id):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["run_id"] != run_id or record["manifest_version"] != 2:
        raise ValueError(f"Unexpected run ID or manifest version in {path}. Choose a new RUN_ID.")
    return record


def check_stage_outputs(stages, actual):
    for stage, details in stages.items():
        expected = details["output_sha256"]
        compare_hashes(f"Outputs for {stage}", expected, {name: actual.get(name) for name in expected})


def require_stages(stages, required):
    incomplete = sorted(stage for stage in required if stages.get(stage, {}).get("status") != "success")
    if incomplete:
        names = ", ".join(f"{stage} ({stages.get(stage, {}).get('status', 'pending')})" for stage in incomplete)
        raise ValueError(f"Incomplete stages: {names}")


def successful_outputs(stages):
    return {name: checksum for details in stages.values() if details["status"] == "success"
            for name, checksum in details["output_sha256"].items()}


def verify(run_id, required_stages=()):
    verify_preregistration()
    directory = run_dir(run_id)
    record = read_record(directory / MANIFEST, run_id)
    compare_hashes("Inputs", record["input_sha256"], input_hashes())
    check_stage_outputs(record["stages"], disk_outputs(directory))
    require_stages(record["stages"], required_stages)
    record["output_sha256"] = successful_outputs(record["stages"])
    return record


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def invalidate_dependents(stages, rerun):
    invalidated = {rerun}
    for stage, requirements in STAGE_DEPENDENCIES.items():
        if invalidated.intersection(requirements):
            invalidated.add(stage)
            if stage in stages:
                stages[stage].update(status="invalidated", invalidated_by=rerun)


def record_outputs(directory, stage, details, stages, before, inputs):
    actual = disk_outputs(directory)
    compare_hashes("Inputs changed during the stage", inputs, input_hashes())
    other_stages = {name: entry for name, entry in stages.items() if name != stage}
    check_stage_outputs(other_stages, actual)
    explicit = DOCUMENT_OUTPUTS if stage == "docs" else (SLIDE_OUTPUT,) if stage == "slides" else ()
    eligible = {name for name in actual if (ROOT / name).is_relative_to(directory)} | set(explicit)
    updated = {name for name in eligible if actual.get(name) != before.get(name)}
    owned = details["output_sha256"].keys() | updated | set(explicit)
    details["output_sha256"] = {name: actual[name] for name in owned if name in actual}


def record_stage(run_id: str, stage: str, command: Sequence[str]) -> int:
    """Run a stage and record its owned outputs even when the command fails or is interrupted.

    Args:
        run_id: Identifier of the reproduction run to create or resume.
        stage: Registered pipeline stage name.
        command: Executable and arguments to run from the project root.

    Returns:
        The exit status, or 130 if the command is interrupted by Ctrl-C.

    Raises:
        ValueError: The stage or run ID is invalid, prerequisites are incomplete, or verification fails.
        OSError: The command cannot start or a required file cannot be read or written.
    """
    if stage not in STAGE_DEPENDENCIES:
        raise ValueError(f"Unknown pipeline stage {stage!r}")
    directory = run_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST
    with (directory / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify_preregistration()
        inputs = input_hashes()
        if path.exists():
            record = read_record(path, run_id)
            compare_hashes("Inputs (choose a new RUN_ID)", record["input_sha256"], inputs)
        else:
            config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
            record = {
                "manifest_version": 2,
                "run_id": run_id,
                "seed": config["seed"],
                "created_at_utc": timestamp(),
                "input_sha256": inputs,
                "stages": {},
            }
        stages = record["stages"]
        before = disk_outputs(directory)
        check_stage_outputs(stages, before)
        require_stages(stages, STAGE_DEPENDENCIES[stage])
        invalidate_dependents(stages, stage)
        start = time.monotonic()
        details = {"started_at_utc": timestamp(), "status": "running",
                   "output_sha256": stages.get(stage, {}).get("output_sha256", {})}
        stages[stage] = details
        write_manifest(path, record)
        status_code = 1
        try:
            try:
                status_code = subprocess.run(command, cwd=ROOT, check=False).returncode
            except KeyboardInterrupt:
                status_code = 130
            record_outputs(directory, stage, details, stages, before, inputs)
        except Exception as error:
            status_code = 1
            details["error"] = str(error)
            raise
        finally:
            details.update(ended_at_utc=timestamp(), elapsed_seconds=round(time.monotonic() - start, 3),
                           exit_code=status_code, status="success" if status_code == 0 else "failed")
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
    for name in STAGE_DEPENDENCIES:
        state = record["stages"].get(name, {}).get("status", "pending")
        print(f"  {name}: {state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
