"""Bound the BTC jump-presence p-value from the archived q=0 worker part.

The CPU server that ran the 200 registered null draws was released before the
stock reducer ran. Its prepared bundle (panel arrays and plan) went with it. The
worker part (`0.csv` and its checked receipt `0.json`) was copied off the server
first. This module checks that part against the frozen observed fits recorded on
the Mac and recomputes the conditional upper bound of `btc_jump_profile_null.bound`.

Checks performed without the bundle:
- the CSV digest equals the digest in the checked worker receipt;
- the worker point key equals the q=0 key of the initial observed LR and of the
  frozen observed grid; both refer to the same panel digest and stock key;
- the stock source digest equals the current `src/btc_jump_inference.py`;
- the observed SV and free SVJD log-likelihoods equal the historical run's
  preliminary jump fit and its Table 5 within 0.005;
- the draws are the registered 200 replications at share zero.

The bound counts failed draws as exceedances. A better final free fit can only
raise the observed LR, so it cannot raise the bound.
"""

import argparse
import math
from pathlib import Path
import shutil

import pandas as pd
import yaml

from . import btc_jump_inference as inference
from .fit_progress import read_checked, write_checked
from .historical_design import HISTORICAL_CONFIG
from .run_manifest import ROOT, run_dir, sha256

STATUS = "conditional_upper_bound_archived_part"
LOGLIK_TOLERANCE = 0.005


def _close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=LOGLIK_TOLERANCE)


def verify(part_dir, interim_dir, historical_run):
    """Return the checked inputs and the recomputed bound without writing anything."""
    part_csv, part_json = part_dir / "0.csv", part_dir / "0.json"
    receipt = read_checked(part_json)
    if sha256(part_csv) != receipt["sha256"]:
        raise ValueError("The archived null draws differ from their worker receipt")
    initial = read_checked(interim_dir / "initial_observed_lr.json")
    grid = read_checked(interim_dir / "observed_grid_identity.json")
    if not (receipt["point_sha256"] == initial["q0_point_sha256"] == grid["q0_point_sha256"]):
        raise ValueError("The worker part is not the frozen q=0 point")
    if initial["panel_sha256"] != grid["panel_sha256"] or initial["stock_key"] != grid["stock_key"]:
        raise ValueError("The initial observed LR and the frozen grid refer to different panels")
    source = ROOT / "src/btc_jump_inference.py"
    if initial["stock_source_sha256"] != sha256(source):
        raise ValueError("The stock jump-inference source changed after the null was frozen")

    config_path = ROOT / HISTORICAL_CONFIG
    config = yaml.safe_load(config_path.read_bytes())
    repetitions = config["reporting"]["calibration"]["repetitions"]
    if receipt["repetitions"] != repetitions:
        raise ValueError("The worker part does not cover the registered repetitions")

    preliminary = read_checked(historical_run / "btc_jump_inference/observed_fit_preliminary.json")
    if preliminary["run_id"] != historical_run.name or preliminary["config_sha256"] != sha256(config_path):
        raise ValueError("The preliminary observed fit belongs to another design")
    fits = {fit["model"]: fit for fit in preliminary["fits"]}
    table5 = pd.read_csv(historical_run / "table5.csv")
    lnl = table5[table5["parameter"] == "lnL"].set_index("model")["options"]
    if not (_close(fits["SV"]["loglik"], initial["observed_sv_loglik"]) and _close(lnl["SV"], initial["observed_sv_loglik"])
            and _close(fits["SVJD"]["loglik"], initial["observed_initial_free_loglik"])
            and _close(lnl["SVJD"], initial["observed_initial_free_loglik"])):
        raise ValueError("The archived observed fits differ from the historical run")
    observed_lr = float(initial["observed_initial_lr"])
    if not math.isclose(observed_lr, 2 * (initial["observed_initial_free_loglik"] - initial["observed_sv_loglik"]),
                        rel_tol=0, abs_tol=1e-6) or observed_lr < 0:
        raise ValueError("The initial observed LR is inconsistent with its log-likelihoods")

    draws = pd.read_csv(part_csv)
    if (len(draws) != repetitions or draws["replication"].tolist() != list(range(1, repetitions + 1))
            or (draws["share_fixed"] != 0).any()):
        raise ValueError("The archived draws are not the registered share-zero replications")
    converged = draws["restricted_success"].astype(bool) & draws["free_success"].astype(bool)
    finite = draws["lr"].map(lambda value: math.isfinite(float(value)))
    good = converged & finite
    failures = int((~good).sum())
    exceedances = int((good & (draws["lr"] >= observed_lr - inference.LR_TOLERANCE)).sum())
    numerator, denominator = 1 + failures + exceedances, 1 + repetitions
    bound = dict(
        status=STATUS,
        observed_lr=observed_lr,
        observed_sv_loglik=initial["observed_sv_loglik"],
        observed_initial_free_loglik=initial["observed_initial_free_loglik"],
        repetitions=repetitions,
        completed=int(good.sum()),
        failures=failures,
        exceedances_at_initial_lr=exceedances,
        threshold_tolerance=inference.LR_TOLERANCE,
        p_upper_bound=numerator / denominator,
        p_upper_bound_fraction=f"{numerator}/{denominator}",
        minimum_completion_met=bool(good.sum() >= math.ceil(inference.MIN_COMPLETION * repetitions)),
        alpha=config["reporting"]["jump_test_alpha"],
        null_lr_quantiles={f"q{int(q * 100)}": float(draws.loc[good, "lr"].quantile(q)) for q in (.5, .9, .95, .99)},
        null_lr_max=float(draws.loc[good, "lr"].max()),
        null_free_share_quantiles={f"q{int(q * 100)}": float(draws.loc[good, "free_share"].quantile(q))
                                   for q in (.5, .9, .95, .99)},
        panel_sha256=initial["panel_sha256"],
        stock_key=initial["stock_key"],
        q0_point_sha256=initial["q0_point_sha256"],
        stock_source_sha256=initial["stock_source_sha256"],
        worker_receipt=receipt,
        historical_run=historical_run.name,
        config_sha256=sha256(config_path),
        condition=("Successful stock final inference on the same frozen CPU panel and fitted SV. The free fit either "
                   "stays at the initial fit or moves to an observed candidate at least as good."),
        missing_evidence=("The prepared bundle (panel arrays, plan and frozen noise generator) was lost with the "
                          "released server. Null noise diagnostics cannot be regenerated from this archive."),
    )
    return part_csv, part_json, bound


def publish(part_dir, interim_dir, historical_run, out):
    part_csv, part_json, bound = verify(part_dir, interim_dir, historical_run)
    if out.exists():
        raise ValueError(f"Choose a new destination: {out}")
    out.mkdir(parents=True)
    shutil.copyfile(part_csv, out / "null_draws.csv")
    shutil.copyfile(part_json, out / "worker_part.json")
    for name in ("initial_observed_lr.json", "observed_grid_identity.json"):
        shutil.copyfile(interim_dir / name, out / name)
    bound["outputs"] = {name: sha256(out / name) for name in (
        "null_draws.csv", "worker_part.json", "initial_observed_lr.json", "observed_grid_identity.json")}
    write_checked(out / "archived_null_bound.json", bound)
    return bound


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part-dir", type=Path, required=True, help="Directory with the worker 0.csv and 0.json")
    parser.add_argument("--interim-dir", type=Path,
                        default=ROOT / "results/historical_sources/cpu_q0/observed_interim")
    parser.add_argument("--historical-run", default="cuda-btc-historical-20261204")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    historical = run_dir(args.historical_run)
    out = args.out_dir or historical / "btc_jump_null_archive"
    try:
        bound = publish(args.part_dir, args.interim_dir, historical, out)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"BTC archived null: {error}\n")
    print(f"BTC jump presence: observed LR {bound['observed_lr']:.1f}, {bound['exceedances_at_initial_lr']} of "
          f"{bound['completed']} null draws at least as large, conditional p <= {bound['p_upper_bound_fraction']}")


if __name__ == "__main__":
    main()
