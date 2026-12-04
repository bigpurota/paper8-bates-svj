"""Publish R3–R6 on the eight registered panels independently of the joint bootstraps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import pandas as pd
import yaml

from src import forward_sensitivity as fs
from src.run_analysis import verify_forward_audit, verify_preregistration, verify_simulations


def estimate_case(task):
    method, support, frame, config = task
    _, metrics, _ = fs._evaluate(frame, config, estimate=fs.fit, estimate_cir=fs.fit_cir,
                                 fit_joint=None, size_recovery_passed=False, fit_jump_presence=None)
    identity = dict(method=method, support=support, trades=len(frame), wednesdays=frame.date.nunique())
    return [identity | row for row in metrics if row["id"] in {"R3", "R4", "R5", "R6"}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cache", "analysis", "simulations", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    config = yaml.safe_load(args.config.read_text())
    audit = args.analysis / "forward_audit"
    inputs = verify_preregistration(args.config, fs.ROOT)
    inputs |= verify_forward_audit(audit, args.cache, fs.ROOT, args.config)
    inputs |= verify_simulations(args.simulations, config, args.config, fs.ROOT)[0]
    inputs |= {args.analysis / "analysis_manifest.json", Path(__file__), Path(fs.__file__)}
    hashes = {str(path): fs.sha256(path) for path in inputs}
    panels = fs.build_panels(config, args.config, args.cache, yaml.safe_load((fs.ROOT / fs.AMENDMENT).read_text()))
    frames, _, common = fs._support(panels)
    tasks = [(method, support, frame if support == "method_specific" else frame.loc[common], config)
             for support in ("common", "method_specific") for method, frame in frames.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(estimate_case, tasks):
            rows.extend(result)
            print(result[0]["method"], result[0]["support"], flush=True)
    target = args.out / "r3_r6.csv"
    temp = target.with_suffix(".partial")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(target)
    report = dict(scope="point estimates R3–R6", common_trades=len(common),
                  input_sha256=hashes, output_sha256={target.name: fs.sha256(target)})
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
