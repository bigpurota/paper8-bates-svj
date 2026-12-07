"""Freeze independently observed positive BTC points using the verified early null."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import btc_jump_inference as inference
from . import btc_jump_profile_shards as shards
from .btc_jump_profile_worker import _portable_runtime
from .fit_progress import read_checked, write_checked

_OBSERVED_CONTEXT = None


def _capture_point(share):
    panel, prepared, groups, starts, plan, free_meta, panel_file, output, budget = _OBSERVED_CONTEXT
    fit_index = inference.SHARE_GRID.index(share) + 1
    start = perf_counter()
    fit = inference._fit_jump(prepared, share, starts, None, budget)
    elapsed = perf_counter() - start
    name = f"{share:g}"
    with TemporaryDirectory(prefix=f".observed-{name}-", dir=output) as temp:
        temporary = Path(temp) / "point"
        temporary.mkdir()
        fit_file = temporary / f"fit-{fit_index}.npz"
        meta = dict(call=shards._fit_call("jump", share, starts, None, budget),
                    result=shards._fit_meta(fit_file, fit))
        report = dict(share=share, elapsed_seconds=elapsed, fit_success=fit.success,
                      fit_sha256=shards.sha256(fit_file), observed=meta)
        if fit.success:
            noise = inference.fit_quote_noise(panel, groups, panel.premium_over_forward - fit.fitted)
            noise_name = f"noise-{name}.npz"
            np.savez_compressed(temporary / noise_name, **{key: getattr(noise, key) for key in shards._NOISE})
            shutil.copyfile(panel_file, temporary / "panel.npz")
            point = dict(share=share, fit=fit_index, noise=noise_name, groups=noise.groups.tolist(),
                         max_nfev=budget, generation=shards._generation(fit, noise))
            observed = [plan["observed"][0], free_meta] + [None] * (fit_index - 2) + [meta]
            packet = dict(plan, observed=observed, grid=[share], points=[point],
                          files={file.name: shards.sha256(file) for file in sorted(temporary.iterdir())})
            report["point_sha256"] = shards._point_key(packet, point)
            write_checked(temporary / "plan.json", packet)
        report["canonical_verification"] = "pending_full_observed_plan"
        write_checked(temporary / "observed.json", report)
        temporary.rename(output / name)
    print(f"Observed q={share:g}: {'converged' if fit.success else 'fit failed'} in {elapsed:.1f} s", flush=True)
    return report


def prepare_points(bundle, initial_path, output, shares, jobs):
    global _OBSERVED_CONTEXT
    _, plan = bundle
    initial = read_checked(initial_path)
    null_point = plan["points"][0]
    if (plan["grid"] != [0.] or plan["runtime"]["cuda"] is not None or len(plan["seeds"]) != 200
            or initial["q0_point_sha256"] != shards._point_key(plan, null_point)
            or initial["panel_sha256"] != plan["panel_sha256"]
            or initial["stock_source_sha256"] != plan["sources"]["src/btc_jump_inference.py"]):
        raise ValueError("An exact early CPU null and its verified initial free fit are required")
    if (not shares or len(set(shares)) != len(shares) or not set(shares) <= set(inference.SHARE_GRID[1:])
            or jobs < 1):
        raise ValueError("Select distinct registered positive shares and a positive worker count")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f"{share:g}").exists() for share in shares):
        raise ValueError("Some selected observed points have already been saved")
    panel_file = shards._file(bundle, "panel.npz")
    with np.load(panel_file, allow_pickle=False) as data:
        panel = inference.OptionPanel(*(data[name] for name in shards._PANEL))
    prepared = inference._PreparedPanel(panel)
    sv, noise = shards._point_data(bundle, null_point)
    groups = noise.groups[noise.row_group]
    budget = null_point["max_nfev"]
    rare, dense = inference._jump_starts(sv.params, prepared.scale)
    start = perf_counter()
    free = inference._fit_jump(prepared, None, (rare, dense), sv, budget)
    free_file = output / "fit-1.npz"
    free_meta = dict(call=shards._fit_call("jump", None, (rare, dense), sv, budget),
                     result=shards._fit_meta(free_file, free))
    if not free.success or shards.sha256(free_file) != initial["fit_sha256"]:
        raise ValueError("Recreated initial free fit does not have the reference A100 fit bytes")
    write_checked(output / "initial-free.json", dict(observed=free_meta, fit_sha256=initial["fit_sha256"],
                 elapsed_seconds=perf_counter() - start, helper_sha256=shards.sha256(Path(__file__))))
    print(f"Verified byte-exact initial free fit in {perf_counter() - start:.1f} s", flush=True)
    warm = free.params if free.params.lam > 0 else rare
    starts = warm, rare
    _OBSERVED_CONTEXT = panel, prepared, groups, starts, plan, free_meta, panel_file, output, budget
    with ProcessPoolExecutor(min(jobs, len(shares)), mp_context=multiprocessing.get_context("fork")) as pool:
        reports = list(pool.map(_capture_point, shares))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--initial-observed", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--q", type=float, nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        frozen = read_checked(args.bundle / "plan.json")["runtime"]
        runtime, ignored = _portable_runtime(shards._runtime(None), frozen)
        print(f"CPU v1 runtime verified; non-dispatched cryptographic flags: {ignored}", flush=True)
        with patch.object(shards, "_runtime", lambda _cuda: runtime):
            bundle = shards._check_bundle(args.bundle, None)
        prepare_points(bundle, args.initial_observed, args.out_dir, args.q, args.jobs)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"BTC early positive points: {error}\n")


if __name__ == "__main__":
    main()
