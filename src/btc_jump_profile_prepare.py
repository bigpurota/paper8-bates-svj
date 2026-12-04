"""Prepare stock BTC profile generators with independent observed fixed-q fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import btc_jump_inference as inference
from . import btc_jump_profile_shards as shards
from .fit_progress import write_checked

_STOCK_JUMP = inference._fit_jump
_FIXED_ARGS = None


def _restricted(q):
    prepared, starts, nested, budget = _FIXED_ARGS
    start = perf_counter()
    fit = _STOCK_JUMP(prepared, q, starts, nested, budget)
    print(f"Observed q={q:g}: {'converged' if fit.success else 'fit failed'} in {perf_counter() - start:.1f} s",
          flush=True)
    return fit


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--reuse-null", type=Path, required=True)
    parser.add_argument("--observed-jobs", type=int, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args, remainder = parser.parse_known_args(argv)
    if args.observed_jobs < 1 or "--cpu" not in remainder or "--early-null" in remainder:
        parser.error("Parallel capture requires CPU mode, positive --observed-jobs and one frozen --reuse-null")
    global _FIXED_ARGS
    try:
        bundle = shards._check_bundle(args.reuse_null, None)
        plan = bundle[1]
        if plan["grid"] != [0.] or plan["points"][0]["share"] != 0. or len(plan["seeds"]) != 200:
            raise ValueError("An early production q=0 freeze is required")
        previous = plan["observed"][0]
        null_fit = shards._fit(bundle, previous["result"])
        futures = {}

        def zero(prepared, seed, budget):
            args = shards._fit_call("zero", 0., [] if seed is None else [seed], None, budget)
            with np.load(shards._file(bundle, "panel.npz"), allow_pickle=False) as panel:
                same = all(np.array_equal(panel[name], getattr(prepared.panel, name)) for name in shards._PANEL)
            if args != previous["call"] or not same:
                raise ValueError("The stock observed null inputs differ from the early packet")
            print("Reused exact frozen observed SV fit", flush=True)
            return null_fit

        def jump(prepared, share, starts, nested, budget):
            global _FIXED_ARGS
            if share is None:
                start = perf_counter()
                fit = _STOCK_JUMP(prepared, share, starts, nested, budget)
                print(f"Observed free SVJD fit: {perf_counter() - start:.1f} s", flush=True)
                return fit
            if not futures:
                _FIXED_ARGS = prepared, starts, nested, budget
                pool = stack.enter_context(ProcessPoolExecutor(args.observed_jobs, mp_context=multiprocessing.get_context("fork")))
                futures.update({q: pool.submit(_restricted, q) for q in inference.SHARE_GRID[1:]})
                print(f"Started {len(futures)} independent observed fixed-q fits on {args.observed_jobs} CPU workers", flush=True)
            saved_panel, saved_starts, saved_nested, saved_budget = _FIXED_ARGS
            if prepared is not saved_panel or starts != saved_starts or nested is not saved_nested or budget != saved_budget:
                raise ValueError("The stock driver changed its fixed-q optimizer starts")
            return futures[share].result()

        with (ExitStack() as stack, patch.object(inference, "_fit_at_zero", zero),
              patch.object(inference, "_fit_jump", jump)):
            shards.main(["prepare", "--bundle", str(args.bundle), *remainder])
        complete = shards.read_checked(args.bundle / "plan.json")
        if shards._point_key(plan, plan["points"][0]) != shards._point_key(complete, complete["points"][0]):
            raise ValueError("Completed plan does not reproduce the frozen null worker fingerprint")
        write_checked(args.bundle / "parallel_observed.json",
                      dict(observed_jobs=args.observed_jobs, source_sha256=shards.sha256(Path(__file__)),
                           plan_sha256=shards.json_digest(complete), q0_point_sha256=shards._point_key(plan, plan["points"][0])))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"BTC parallel preparation: {error}\n")


if __name__ == "__main__":
    main()
