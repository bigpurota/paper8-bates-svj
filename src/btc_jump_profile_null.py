"""Publish verified CPU q=0 evidence and calibrate it using the frozen observed grid."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import btc_jump_inference as inference
from . import btc_jump_profile_shards as shards
from .btc_jump_profile_worker import _portable_runtime
from .fit_progress import read_checked, write_checked


def _null_point(plan):
    point = plan["points"][0]
    if point["share"] != 0. or plan["runtime"]["cuda"] is not None:
        raise ValueError("An observed CPU null and its generator are required")
    return point


def _receipt(plan, point, checkpoint):
    return dict(panel_sha256=plan["panel_sha256"], stock_key=plan["stock_key"],
                plan_sha256=shards.json_digest(plan), point_sha256=shards._point_key(plan, point),
                generation=point["generation"], seed_states=plan["seeds"], source_sha256=plan["sources"],
                checkpoint=checkpoint)


def snapshot(bundle, part, out):
    """Export only completed draws and aggregate null fit and noise diagnostics."""
    _, plan = bundle
    point = _null_point(plan)
    _, checkpoint = shards._checkpoint(part, plan, point)
    fit, frozen_noise = shards._point_data(bundle, point)
    with np.load(shards._file(bundle, "panel.npz"), allow_pickle=False) as data:
        panel = inference.OptionPanel(*(data[name] for name in shards._PANEL))
    groups = frozen_noise.groups[frozen_noise.row_group]
    noise = inference.fit_quote_noise(panel, groups, panel.premium_over_forward - fit.fitted)
    if shards._generation(fit, noise) != point["generation"]:
        raise ValueError("Independently reconstructed null diagnostics do not match the frozen generator")
    if out.exists():
        raise ValueError(f"Choose a new null snapshot destination: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".null-snapshot-", dir=out.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        (stage / "null_draws.csv").write_bytes((part / "0.csv").read_bytes())
        if shards.sha256(stage / "null_draws.csv") != checkpoint["sha256"]:
            raise ValueError("Null checkpoint changed after verification")
        pd.DataFrame([dict(model="SV", share_fixed=0., loglik=fit.loglik, nfev=fit.nfev, **asdict(fit.params))]).to_csv(
            stage / "observed_null_fit.csv", index=False)
        pd.DataFrame(dict(date=np.unique(panel.day), variance=fit.variance)).to_csv(stage / "null_variance.csv", index=False)
        noise.components.to_csv(stage / "null_noise_components.csv", index=False)
        noise.correlations.to_csv(stage / "null_noise_correlations.csv", index=False)
        receipt = _receipt(plan, point, checkpoint)
        receipt["outputs"] = {path.name: shards.sha256(path) for path in sorted(stage.iterdir())}
        receipt["status"] = "draw_checkpoint_only"
        write_checked(stage / "null_snapshot.json", receipt)
        stage.rename(out)


def reduce_null(bundle, part, run, out):
    """Invoke the original publisher using all frozen observed fits and only q=0 draws."""
    directory, plan = bundle
    point = _null_point(plan)
    if tuple(plan["grid"]) != inference.SHARE_GRID:
        raise ValueError("Null calibration needs the original whole observed grid for its free-fit warm start")
    _, checkpoint = shards._checkpoint(part, plan, point)
    null_view = plan | {"grid": None, "points": [point]}
    shards._reduce((directory, null_view), [part], run, out=out)
    summary_path = out / "jump_inference.json"
    summary = json.loads(summary_path.read_bytes())
    if summary["profile_status"] != "not_requested" or summary["bootstrap_requested"] != len(plan["seeds"]):
        raise ValueError("Stock reducer did not publish the requested null calibration")
    receipt = _receipt(plan, point, checkpoint)
    receipt["summary_sha256"] = shards.sha256(summary_path)
    receipt["status"] = "stock_null_calibrated"
    receipt["pending_positive_q"] = [q for q in plan["grid"] if q != 0.]
    write_checked(out / "null_calibration_identity.json", receipt)


def bound(bundle, part, initial, out):
    """Bound the eventual stock MC p-value conditional on successful final inference."""
    _, plan = bundle
    point = _null_point(plan)
    draws, checkpoint = shards._checkpoint(part, plan, point)
    initial = read_checked(initial)
    if (initial["panel_sha256"] != plan["panel_sha256"] or initial["stock_key"] != plan["stock_key"]
            or initial["q0_point_sha256"] != shards._point_key(plan, point)
            or initial["stock_source_sha256"] != plan["sources"]["src/btc_jump_inference.py"]):
        raise ValueError("Initial free-fit identity differs from the frozen null")
    observed_lr = initial["observed_initial_lr"]
    if not np.isfinite(observed_lr) or observed_lr < 0:
        raise ValueError("Initial observed LR must be finite and nonnegative")
    llr = draws["lr"].to_numpy(dtype=float)
    good = np.isfinite(llr)
    failures = int(np.count_nonzero(~good))
    exceedances = int(np.count_nonzero(good & (llr >= observed_lr - inference.LR_TOLERANCE)))
    out.mkdir(parents=True, exist_ok=True)
    write_checked(out / "null_p_upper_bound.json", dict(
        status="conditional_upper_bound", initial=initial, checkpoint=checkpoint,
        repetitions=len(llr), completed=len(llr) - failures, failures=failures,
        minimum_completion_met=bool(np.count_nonzero(good) >= np.ceil(inference.MIN_COMPLETION * len(llr))),
        exceedances_at_initial_lr=exceedances, threshold_tolerance=inference.LR_TOLERANCE,
        p_upper_bound=(1 + failures + exceedances) / (1 + len(llr)),
        exceedance_rank_invariant=exceedances == 0,
        condition="Successful stock final inference on the same frozen CPU panel and SV. The free fit either stays "
                  "at the initial fit or is updated to an observed candidate at least as good as the initial fit."
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("snapshot", "reduce", "bound"):
        command = commands.add_parser(name)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--part", type=Path, required=True)
        command.add_argument("--out-dir", type=Path, required=True)
        if name == "bound":
            command.add_argument("--initial-observed", type=Path, required=True)
        if name == "reduce":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--analysis-dir", type=Path, required=True)
            command.add_argument("--cache", type=Path)
            command.add_argument("--simulations-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        plan = shards.read_checked(args.bundle / "plan.json")
        runtime, ignored = _portable_runtime(shards._runtime(None), plan["runtime"])
        print(f"CPU v1 runtime verified; non-dispatched cryptographic flags: {ignored}", flush=True)
        with patch.object(shards, "_runtime", lambda _cuda: runtime):
            bundle = shards._check_bundle(args.bundle, None)
        if len(plan["seeds"]) != 200:
            raise ValueError("The registered 200 draws are required")
        if args.command == "snapshot":
            snapshot(bundle, args.part, args.out_dir)
        elif args.command == "bound":
            bound(bundle, args.part, args.initial_observed, args.out_dir)
        else:
            run = partial(inference.run_market, args.config.resolve(), args.analysis_dir.resolve(),
                          cache=args.cache, simulations=args.simulations_dir, null_only=True)
            reduce_null(bundle, args.part, run, args.out_dir)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"BTC profile null: {error}\n")


if __name__ == "__main__":
    main()
