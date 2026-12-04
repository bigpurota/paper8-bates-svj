"""Record compact observed-grid evidence and outstanding bootstrap work."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import btc_jump_inference as inference
from . import btc_jump_profile_shards as shards
from .estimate import _gaussian_loglik
from .fit_progress import read_checked, write_checked

_LOG = re.compile(r"^Observed q=(\S+): (converged|fit failed) in (\S+) s$", re.MULTILINE)


def _index_share(index):
    if index == 0:
        return 0.
    if 2 <= index <= len(inference.SHARE_GRID):
        return inference.SHARE_GRID[index - 1]
    return None


def _staged_fits(workspace, premiums):
    rows = []
    for bundle in sorted(workspace.glob(".profile-plan-*/bundle")):
        for path in sorted(bundle.glob("fit-*.npz")):
            index = int(path.stem.removeprefix("fit-"))
            try:
                with np.load(path, allow_pickle=False) as data:
                    residual = premiums - data["fitted"]
                    variance = np.quantile(data["variance"], [0., .5, 1.])
                fit_sha = shards.sha256(path)
            except (OSError, EOFError, ValueError):
                continue
            sse = float(residual @ residual)
            rows.append(dict(attempt=bundle.parent.name, observed_fit_index=index, q=_index_share(index),
                             loglik=_gaussian_loglik(sse, len(premiums)), sse=sse, fit_sha256=fit_sha,
                             variance_min=variance[0], variance_median=variance[1], variance_max=variance[2],
                             frozen_parameters_available=False))
    return rows


def _initial_lr(workspace, bundle, log, complete, staged):
    _, plan = bundle
    point = plan["points"][0]
    null = plan["observed"][0]["result"]
    if complete is not None:
        initial = complete["observed"][1]["result"]
        if not initial["success"] or shards._point_key(complete, complete["points"][0]) != shards._point_key(plan, point):
            raise ValueError("Full observed fit does not match the early CPU null")
        loglik, source_sha = initial["loglik"], complete["files"][initial["file"]]
    else:
        if not all(token in log for token in ("Reused exact frozen observed SV fit", "Observed free SVJD fit:",
                                               "Started 14 independent observed fixed-q fits")):
            return None
        started = (workspace / "prepare-parallel.pid").stat().st_mtime
        matches = [row for row in staged if row["observed_fit_index"] == 1 and
                   (workspace / row["attempt"] / "bundle/fit-1.npz").stat().st_mtime >= started]
        if len(matches) != 1:
            return None
        initial = matches[0]
        null_file = workspace / initial["attempt"] / "bundle/fit-0.npz"
        if shards.sha256(null_file) != plan["files"][null["file"]]:
            raise ValueError("Parallel observed capture did not reuse the exact frozen CPU SV")
        loglik, source_sha = initial["loglik"], initial["fit_sha256"]
    return dict(observed_initial_lr=max(0., 2. * (loglik - null["loglik"])),
                observed_initial_free_loglik=loglik, observed_sv_loglik=null["loglik"],
                fit_sha256=source_sha, panel_sha256=plan["panel_sha256"],
                stock_key=plan["stock_key"], q0_point_sha256=shards._point_key(plan, point),
                stock_source_sha256=plan["sources"]["src/btc_jump_inference.py"],
                source="full_frozen_observed_plan" if complete else "verified_parallel_initial_free_fit")


def record(workspace, out):
    early = workspace / "q0"
    _, plan = bundle = shards._check_bundle(early, None)
    with np.load(shards._file(bundle, "panel.npz"), allow_pickle=False) as data:
        staged = _staged_fits(workspace, data["premium_over_forward"])
    log = (workspace / "prepare-parallel.log").read_text(encoding="utf-8")
    observed = {float(q): (state, float(seconds)) for q, state, seconds in _LOG.findall(log)}
    complete_dir = next((candidate for candidate in (workspace / "full-plan-parallel", workspace / "full-plan")
                         if (candidate / "plan.json").is_file()), None)
    complete = read_checked(complete_dir / "plan.json") if complete_dir else None
    known_points = {point["share"]: point for point in complete["points"]} if complete else {}
    pending = []
    for share in inference.SHARE_GRID[1:]:
        state, seconds = observed.get(share, ("pending", None))
        if complete:
            state = "converged" if share in known_points else "fit failed"
        pending.append(dict(q=share, observed_status=state, observed_wall_seconds=seconds,
                            frozen_generator_available=share in known_points,
                            bootstrap_repetitions_requested=len(plan["seeds"]), bootstrap_timing_available=False))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pending).to_csv(out / "positive_q_plan.csv", index=False)
    if staged:
        pd.DataFrame(staged).to_csv(out / "observed_staged_fits.csv", index=False)
    payload = dict(panel_sha256=plan["panel_sha256"], stock_key=plan["stock_key"], seed_states=plan["seeds"],
                   full_plan_sha256=shards.json_digest(complete) if complete else None,
                   q0_point_sha256=shards._point_key(plan, plan["points"][0]))
    if complete:
        payload["observed"] = complete["observed"]
        payload["source_sha256"] = complete["sources"]
    payload["outputs"] = {path.name: shards.sha256(path) for path in sorted(out.glob("*.csv"))}
    write_checked(out / "observed_grid_identity.json", payload)
    initial = _initial_lr(workspace, bundle, log, complete, staged)
    if initial is not None:
        write_checked(out / "initial_observed_lr.json", initial)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        record(args.workspace, args.out_dir)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"BTC observed grid progress: {error}\n")


if __name__ == "__main__":
    main()
