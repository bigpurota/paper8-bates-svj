"""Package historical research code, reported results and source receipts."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ("src/*.py", "src/*.yaml", "tests/*.py", "docs/preregistration/*", "docs/presentation/*.md",
         "docs/RUNTIME.md", "docs/diagnostics/*.md", "slides/*.tex", "slides/*.yaml", "slides/ROLES.md", "slides/SPEECH.md", "README.md",
         "requirements.txt", "Makefile", "config.yaml", "DEVIATIONS.md", "data/paper_digitized/*.csv",
         "results/historical_sources/README.md", "results/historical_sources/download_requests.jsonl.gz",
         "results/historical_sources/uwa_published_csv_wednesday_prices.csv",
         "results/historical_sources/*/annual_*.csv", "results/historical_sources/*/summary_source.json",
         "results/historical_sources/*/historical_coverage.pdf",
         "results/historical_sources/early_native/by_date.csv", "results/historical_sources/early_native/by_year.csv",
         "results/historical_sources/early_native/inputs_sha256.csv", "results/historical_sources/early_native/resources.csv",
         "results/historical_sources/weekly_futures/table7.csv",
         "results/historical_sources/calendar_comparison.csv",
         "results/historical_sources/cpu_q0/**/*.csv", "results/historical_sources/cpu_q0/**/*.json",
         "results/wp5-u1-*/*.csv", "results/wp5-u1-*/*.json", "results/wp5-u1-*/*.md",
         "results/wp5-u1-*/*.png", "results/wp5-u1-*/*.pdf",
         "results/runtime/manifest.json", "results/runtime/source-*.tar.gz",
         "results/timeseries/power*.csv", "results/timeseries/power.png", "results/timeseries/METHOD.md",
         "results/simulations/*.csv", "results/simulations/*.json",
         "results/simulations_first_run/*.csv", "results/simulations_first_run/*.json",
         "results/gpu/*.json", "results/pricing/*.csv",
         "results/constrained_recovery/*.json", "results/constrained_recovery/*.csv",
         "results/btc_20261204/simulations/*.csv", "results/btc_20261204/simulations/*.json",
         "results/btc_20261204/*.pdf", "results/vrp/*.csv", "results/vrp/*.json",
         "results/cpu-btc-table6-stock-20261204/*.csv", "results/cpu-btc-table6-stock-20261204/*.json")
OUTPUT_SUFFIXES = {".csv", ".json", ".png", ".pdf", ".yaml", ".md"}


def build(out):
    results = ROOT / "results"
    if not (results / "historical_sources/download_requests.jsonl.gz").is_file():
        raise ValueError("The historical download registry is missing.")
    files = {path for pattern in SCOPE for path in ROOT.glob(pattern)
             if path.is_file() and not path.name.startswith(".")}
    stages = {}
    for folder in sorted(results.glob("cuda-btc-*")):
        for path in folder.rglob("*"):
            parts = path.relative_to(folder).parts
            if (path.is_file() and (path.suffix in OUTPUT_SUFFIXES or path.name.endswith("HANDOFF.sha256"))
                    and not any(p.startswith(".") for p in parts) and not path.name.startswith("weekly_")
                    and path.name != "common_support.csv"
                    and not {"logs", "temp", "snapshot", "data", "cache", "raw"}.intersection(parts)):
                files.add(path)
        report = folder / "history_pipeline.json"
        if report.exists():
            stages[folder.name] = json.loads(report.read_bytes()).get("status")
    hashes = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, suffix=".zip", delete=False) as scratch:
        temporary = Path(scratch.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for path in sorted(files):
                if path.resolve() != path:
                    raise ValueError(f"Unexpected symlink in research output: {path}")
                name = path.relative_to(ROOT).as_posix()
                content = path.read_bytes()
                hashes[name] = hashlib.sha256(content).hexdigest()
                archive.writestr(name, content)
            summary = dict(purpose="Historical research results and redownload registry",
                           server_stage_status=stages, sha256=hashes)
            archive.writestr("CONTENTS.json", json.dumps(summary, indent=2, sort_keys=True))
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
        temporary.replace(out)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/paper8-historical-results.zip")
    build(parser.parse_args().out)
