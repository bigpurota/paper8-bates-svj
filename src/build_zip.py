"""Build the submission ZIP from verified files with an explicit scope."""

import argparse
from pathlib import Path

from src.release_zip import verified_zip
from src.run_manifest import ARCHIVED_SIMULATIONS, DOCUMENT_OUTPUTS, MANIFEST, RELEASE_STAGES, ROOT, SLIDE_OUTPUT, run_dir, verify


RELEASE_FILES = (
    ".gitignore", "CLAUDE.md", "config.yaml", "DEVIATIONS.md", "Makefile", "README.md", "requirements.txt",
    "slides/deck.tex", "slides/meta.yaml", "slides/ROLES.md", SLIDE_OUTPUT, *DOCUMENT_OUTPUTS,
)
INPUT_LOCATIONS = {
    "src": {".py", ".yaml"},
    "tests": {".py"},
    "docs/preregistration": {".md", ".sha256", ".yaml"},
    "docs/presentation": {".md"},
    "data/cache": {".parquet", ".json"},
    "data/paper_digitized": {".csv", ".json", ".md", ".png", ".svg"},
    **{f"results/{name}": {".csv", ".json"} for name in ARCHIVED_SIMULATIONS},
}
RESULT_SUFFIXES = {".csv", ".json", ".md", ".parquet", ".pdf", ".png", ".svg", ".yaml"}
SOURCE_REGISTRY = "results/historical_sources/download_requests.jsonl.gz"


def allowed_input(name):
    path = Path(name)
    return name in RELEASE_FILES or any(
        path.is_relative_to(location) and path.suffix in suffixes
        for location, suffixes in INPUT_LOCATIONS.items()
    )


def archive_files(run_id, record):
    result_path = run_dir(run_id).relative_to(ROOT)
    inputs = set(record["input_sha256"])
    outputs = set(record["output_sha256"])
    unlisted = sorted(name for name in inputs if not allowed_input(name))
    for name in outputs.difference(RELEASE_FILES):
        result = Path(name)
        if not result.is_relative_to(result_path) or result.suffix not in RESULT_SUFFIXES:
            unlisted.append(name)
    if unlisted:
        raise ValueError(f"Files outside the ZIP allowlist: {', '.join(sorted(unlisted))}")
    names = inputs | outputs | set(RELEASE_FILES) | {(result_path / MANIFEST).as_posix(), SOURCE_REGISTRY}
    for name in sorted(names):
        member = Path(name)
        if (member.is_relative_to("data/cache") or member.suffix == ".parquet"
                or member.name.startswith("weekly_") or member.name == "common_support.csv"):
            continue
        path = ROOT / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Required archive file missing or symlinked: {name}")
        yield path, name


def build_zip(run_id: str, destination: Path) -> None:
    """Verify the run and publish a submission ZIP containing its allowed files.

    Args:
        run_id: Identifier of the completed reproduction run.
        destination: Path to replace with the verified ZIP.

    Raises:
        ValueError: A stage is incomplete, a checksum differs, or the archive scope is invalid.
        OSError: A required file cannot be read or the archive cannot be written.
    """
    record = verify(run_id, RELEASE_STAGES)
    files = list(archive_files(run_id, record))
    with verified_zip(destination, compresslevel=6) as archive:
        for path, name in files:
            archive.write(path, f"paper8-bates-svj/{name}")
    print(f"Created {destination} with {len(files)} verified files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="replication")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/Team12-Paper8.zip")
    args = parser.parse_args()
    try:
        build_zip(args.run_id, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
