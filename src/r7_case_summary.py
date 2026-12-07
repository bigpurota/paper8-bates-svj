"""Summarize an R7 case directory written by r7_forward_cases, with undefined values stored as null.

`r7_calibration.summarize` writes NaN Monte Carlo bounds when fewer than 90% of the draws converge, which strict
JSON rejects. Editing either hashed module would invalidate the identity of existing checkpoints, so this
module repeats the same arithmetic (`joint_fit._summarize_lr`) and writes `r7_summary.json` with nulls instead.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .fit_progress import read_checked, write_checked
from .joint_fit import _summarize_lr
from .run_manifest import sha256


def _finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def summarize_case(case, repetitions=199):
    observed = read_checked(case / "observed.json")
    digest = sha256(case / "observed.json")
    draws = np.full(repetitions, np.nan)
    present = 0
    for index in range(repetitions):
        path = case / "draws" / f"{index:03d}.json"
        if path.exists():
            record = read_checked(path)
            if record["identity_sha256"] != digest or record["draw"] != index:
                raise ValueError(f"{path} belongs to another observed fit")
            present += 1
            draws[index] = record["lr"] if record["lr"] is not None else np.nan
    if present < repetitions:
        raise ValueError(f"{case}: only {present} of {repetitions} draws are on disk")
    statistic = observed["statistic_r7"]
    summary = _summarize_lr(statistic, draws, df=2)
    valid = draws[np.isfinite(draws)]
    result = dict(
        status="ok" if math.isfinite(summary.p_value) else "insufficient_successful_draws",
        statistic_r7=statistic, repetitions=repetitions, successful_draws=int(valid.size),
        exceedances=int(np.count_nonzero(valid >= statistic - 1e-9)),
        p_bootstrap=_finite(summary.p_value), p_chi2_2_diagnostic=_finite(summary.p_chi2),
        mc_interval=[_finite(value) for value in summary.mc_interval],
        null_lr_quantiles={f"q{int(q * 100)}": _finite(np.quantile(valid, q)) if valid.size else None
                           for q in (.5, .9, .95, .99)},
        identity=observed["identity"], observed_sha256=digest, summarizer="src/r7_case_summary.py")
    write_checked(case / "r7_summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--repetitions", type=int, default=199)
    args = parser.parse_args(argv)
    for case in args.cases:
        result = summarize_case(case, args.repetitions)
        print(case.name, json.dumps({key: value for key, value in result.items() if key != "identity"}))


if __name__ == "__main__":
    main()
