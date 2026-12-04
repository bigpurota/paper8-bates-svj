"""Freeze, compute and reduce whole-point shards of the registered BTC profile."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, fields
from functools import partial
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
from numpy._core._multiarray_umath import __cpu_features__

from . import btc_jump_inference as inference
from . import cuda_cli, cuda_estimate
from .fit_progress import json_digest, read_checked, write_checked
from .run_analysis import option_panel, sha256

_SOURCE = ("btc_jump_profile_shards", "btc_jump_inference", "estimate", "pricing", "fit_progress",
           "cuda_cli", "cuda_estimate", "run_analysis")
_PANEL = tuple(field.name for field in fields(inference.OptionPanel))
_NOISE = ("row_group", "row_week", "trade_variance", "shock_variance", "ar1", "innovation_correlation")
_DIAGNOSTICS = ("cells", "components", "correlations")
_DRAW_COLUMNS = ("lr", "free_share", "restricted_success", "free_success", "restricted_nfev",
                 "free_nfev", "replication", "share_fixed")


def _sources():
    source = Path(inference.__file__).parent
    return {f"src/{name}.py": sha256(Path(__file__) if name == "btc_jump_profile_shards"
                                    else source / f"{name}.py") for name in _SOURCE}


def _runtime(cuda):
    details = dict(python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                numpy_build=np.__config__.show(mode="dicts")["Build Dependencies"],
                scipy_build=scipy.show_config(mode="dicts")["Build Dependencies"],
                simd=sorted(key for key, enabled in __cpu_features__.items() if enabled),
                threading={name: os.environ.get(name) for name in (
                    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE",
                    "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE")}, cuda=cuda)
    return json.loads(json.dumps(details))


def _generation(generator, noise):
    """Match the native checkpoint key, including its historical byte order."""
    signature = hashlib.sha256(json.dumps(asdict(generator.params)).encode())
    for array in (generator.fitted, noise.trade_variance, noise.shock_variance,
                  noise.ar1, noise.innovation_correlation):
        signature.update(array.tobytes())
    return signature.hexdigest()


def _seed_plan(seeds):
    return [dict(seed.state, spawn_key=list(seed.spawn_key)) for seed in seeds]


def _seed(state):
    return np.random.SeedSequence(**state)


def _fit_meta(path, fit):
    np.savez_compressed(path, fitted=fit.fitted, variance=fit.variance)
    return dict(params=asdict(fit.params), loglik=fit.loglik, success=fit.success, nfev=fit.nfev,
                file=path.name)


def _fit(bundle, meta):
    with np.load(_file(bundle, meta["file"]), allow_pickle=False) as data:
        return inference._Fit(inference.BatesParams(**meta["params"]), data["variance"], data["fitted"],
                              meta["loglik"], meta["success"], meta["nfev"])


def _fit_call(kind, share, starts, nested, budget):
    return dict(kind=kind, share=share, starts=[asdict(start) for start in starts],
                nested=asdict(nested.params) if nested is not None else None, max_nfev=budget)


def _file(bundle, name):
    directory, plan = bundle
    if Path(name).name != name or sha256(directory / name) != plan["files"][name]:
        raise ValueError(f"Frozen bundle file failed checksum: {name}")
    return directory / name


def _check_bundle(directory, cuda):
    plan = read_checked(directory / "plan.json")
    if plan["schema"] != 1 or plan["sources"] != _sources() or plan["runtime"] != _runtime(cuda):
        raise ValueError("The source or numerical runtime differs from the frozen profile plan")
    return directory, plan


def _point_key(plan, point):
    fit = plan["observed"][point["fit"]]
    names = ("panel.npz", fit["result"]["file"], point["noise"])
    files = {name: plan["files"][name] for name in names}
    return json_digest(dict(point=point, fit=fit, files=files, stock_key=plan["stock_key"],
                            panel_sha256=plan["panel_sha256"], sources=plan["sources"],
                            runtime=plan["runtime"], seeds=plan["seeds"]))


def _point_data(bundle, point, *, diagnostics=False):
    fit = _fit(bundle, bundle[1]["observed"][point["fit"]]["result"])
    with np.load(_file(bundle, point["noise"]), allow_pickle=False) as data:
        tables = [pd.read_parquet(_file(bundle, f"noise-{point['share']:g}-{name}.parquet"))
                  for name in _DIAGNOSTICS] if diagnostics else [None] * len(_DIAGNOSTICS)
        noise = inference.QuoteNoise(np.asarray(point["groups"]), *(data[name] for name in _NOISE), *tables)
    if _generation(fit, noise) != point["generation"]:
        raise ValueError(f"Frozen generator failed verification for q={point['share']:g}")
    return fit, noise


def _checkpoint_key(checkpoint):
    if not isinstance(checkpoint, partial) or checkpoint.func is not inference._checkpoint_draws:
        raise ValueError("Stock driver checkpoint interface has changed")
    return checkpoint.args[0].name


def _freeze(directory, cuda, run, *, full=True, early_null=None, stock_cuda=False):
    """Tap the stock market entry point and store exact inputs to its bootstrap."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ValueError(f"Choose a new frozen bundle: {directory}")
    analyze, fit_zero, fit_jump = inference.analyze_panel, inference._fit_at_zero, inference._fit_jump
    points, observed, fit_ids, inputs = [], [], {}, {}
    with TemporaryDirectory(prefix=".profile-plan-", dir=directory.parent) as temp:
        work = Path(temp)
        frozen = work / "bundle"
        frozen.mkdir()
        plan = dict(schema=1, sources=_sources(), runtime=_runtime(cuda), stock_cuda=stock_cuda,
                    observed=observed, points=points)

        def record(call, result):
            index = len(observed)
            observed.append(dict(call=call, result=_fit_meta(frozen / f"fit-{index}.npz", result)))
            fit_ids[id(result)] = (index, result)
            return result

        def capture_zero(prepared, seed, max_nfev):
            call = _fit_call("zero", 0., [] if seed is None else [seed], None, max_nfev)
            result = record(call, fit_zero(prepared, seed, max_nfev))
            if early_null is not None and result.success:
                panel = prepared.panel
                noise = inference.fit_quote_noise(panel, inputs["groups"], panel.premium_over_forward - result.fitted)
                seeds = np.random.SeedSequence([inputs["seed"], 883]).spawn(inputs["repetitions"])
                save_point(panel, 0., result, noise, max_nfev, seeds)
                early_plan = dict(plan, observed=list(observed), points=list(points), grid=[0.])
                early_plan["files"] = {item.name: sha256(item) for item in frozen.iterdir()}
                _export((frozen, early_plan), early_null, [0.])
                points.clear()
                print(f"q=0: early frozen worker packet ready at {early_null}", flush=True)
            return result

        def capture_jump(prepared, share, starts, nested, max_nfev):
            call = _fit_call("jump", share, starts, nested, max_nfev)
            return record(call, fit_jump(prepared, share, starts, nested, max_nfev))

        def save_point(panel, share, generator, noise, max_nfev, seeds):
            if "seeds" not in plan:
                np.savez_compressed(frozen / "panel.npz", **{name: getattr(panel, name) for name in _PANEL})
                plan["seeds"] = _seed_plan(seeds)
            if plan["seeds"] != _seed_plan(seeds):
                raise ValueError("Stock driver changed its pointwise seed schedule")
            name = f"noise-{share:g}"
            np.savez_compressed(frozen / f"{name}.npz", **{key: getattr(noise, key) for key in _NOISE})
            for key in _DIAGNOSTICS:
                getattr(noise, key).to_parquet(frozen / f"{name}-{key}.parquet", index=False)
            points.append(dict(share=share, fit=fit_ids[id(generator)][0], noise=f"{name}.npz",
                               groups=noise.groups.tolist(), max_nfev=max_nfev,
                               generation=_generation(generator, noise)))

        def collect(panel, share, generator, noise, max_nfev, seeds, jobs):
            save_point(panel, share, generator, noise, max_nfev, seeds)
            # This placeholder exists only inside the scratch invocation, whose outputs are discarded.
            return pd.DataFrame({"lr": [np.nan], "free_share": [np.nan]}), 0., False

        def capture(frame, config, **kwargs):
            if not kwargs["profile"]:
                raise ValueError("A full stock profile invocation is required for freezing")
            inputs.update(groups=frame["group_id"], seed=config["seed"],
                          repetitions=config["reporting"]["calibration"]["repetitions"])
            plan["stock_key"] = _checkpoint_key(kwargs["checkpoint"])
            plan["panel_sha256"] = inference._panel_digest(option_panel(frame, inference.OptionPanel), frame["group_id"])
            kwargs.update(checkpoint=collect, publish_null=None, fit_progress=None)
            with patch.object(inference, "_fit_at_zero", capture_zero), patch.object(inference, "_fit_jump", capture_jump):
                summary, tables = analyze(frame, config, **kwargs)
            plan["grid"] = summary["profile_grid"]
            if full and (tuple(plan["grid"]) != inference.SHARE_GRID or len(plan["seeds"]) != 200):
                raise ValueError("The registered 15 × 200 profile is required")
            return summary, tables

        with patch.object(inference, "analyze_panel", capture):
            run(work / "scratch")
        plan["files"] = {path.name: sha256(path) for path in sorted(frozen.iterdir())}
        write_checked(frozen / "plan.json", plan)
        frozen.rename(directory)
    return plan


def _checkpoint(directory, plan, point, *, legacy=False):
    stem = f"{point['share']:g}"
    path = directory / f"{stem}.csv"
    meta = json.loads(path.with_suffix(".json").read_bytes()) if legacy else read_checked(path.with_suffix(".json"))
    expected = dict(generation=point["generation"], repetitions=len(plan["seeds"]),
                    max_nfev=point["max_nfev"], sha256=sha256(path))
    if not legacy:
        expected["point_sha256"] = _point_key(plan, point)
    elapsed = meta["elapsed_seconds"]
    if any(meta.get(key) != value for key, value in expected.items()) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"Checkpoint identity or file checksum mismatch: {path}")
    frame = pd.read_csv(path)
    if (tuple(frame.columns) != _DRAW_COLUMNS or len(frame) != expected["repetitions"]
            or not np.array_equal(frame["replication"], np.arange(1, len(frame) + 1))
            or not frame["share_fixed"].eq(point["share"]).all()
            or not all(pd.api.types.is_bool_dtype(frame[key]) for key in ("restricted_success", "free_success"))):
        raise ValueError(f"Checkpoint is not a complete ordered point: {path}")
    return frame, meta


def _compute(bundle, output, shares, *, jobs=1, legacy=None):
    _, plan = bundle
    points = {point["share"]: point for point in plan["points"]}
    if not shares or len(set(shares)) != len(shares) or not set(shares) <= points.keys() or jobs < 1:
        raise ValueError("Select distinct points with successful observed fits and positive --jobs")
    if legacy is not None and plan["stock_cuda"] and plan["runtime"]["cuda"] is None:
        raise ValueError("A CPU-only profile with CUDA ancestry cannot adopt legacy checkpoints")
    if legacy is not None and legacy.name != plan["stock_key"]:
        raise ValueError("Legacy input must be the stock .checkpoints/<input-key> directory from this plan")
    output.mkdir(parents=True, exist_ok=True)
    with np.load(_file(bundle, "panel.npz"), allow_pickle=False) as data:
        panel = inference.OptionPanel(*(data[name] for name in _PANEL))
    seeds = [_seed(state) for state in plan["seeds"]]
    for share in shares:
        point = points[share]
        filename = output / f"{share:g}.csv"
        with filename.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                _checkpoint(output, plan, point)
            except (OSError, KeyError, TypeError, ValueError):
                pass
            else:
                print(f"q={share:g}: verified completed shard", flush=True)
                continue
            fit, noise = _point_data(bundle, point)
            with TemporaryDirectory(prefix=".point-", dir=output) as temp:
                staged = Path(temp) / filename.name
                if legacy is not None:
                    try:
                        _, meta = _checkpoint(legacy, plan, point, legacy=True)
                        shutil.copyfile(legacy / filename.name, staged)
                        if sha256(staged) != meta["sha256"]:
                            raise ValueError("Legacy checkpoint changed while copying")
                    except (OSError, KeyError, TypeError, ValueError) as error:
                        staged.unlink(missing_ok=True)
                        print(f"q={share:g}: legacy checkpoint unavailable ({error})", flush=True)
                    else:
                        print(f"q={share:g}: adopted stock checkpoint", flush=True)
                if not staged.is_file():
                    print(f"q={share:g}: running {len(seeds)} stock bootstrap draws", flush=True)
                    start = perf_counter()
                    draws = inference._bootstrap(panel, share, fit, noise, point["max_nfev"], seeds, jobs)
                    meta = dict(elapsed_seconds=perf_counter() - start)
                    draws.to_csv(staged, index=False)
                    origin = "worker"
                else:
                    origin = "legacy_stock"
                meta = dict(elapsed_seconds=meta["elapsed_seconds"], generation=point["generation"],
                            repetitions=len(seeds), max_nfev=point["max_nfev"], sha256=sha256(staged),
                            point_sha256=_point_key(plan, point), origin=origin)
                write_checked(staged.with_suffix(".json"), meta)
                _checkpoint(staged.parent, plan, point)
                staged.replace(filename)
                staged.with_suffix(".json").replace(filename.with_suffix(".json"))
                print(f"q={share:g}: finished in {meta['elapsed_seconds']:.1f} s", flush=True)


def _reduce(bundle, shard_dirs, run, *, out):
    """Use the stock calibration/publication path with its frozen fits and draws."""
    _, plan = bundle
    checked, problems = {}, []
    for point in plan["points"]:
        share = point["share"]
        results, invalid = [], []
        for directory in shard_dirs:
            try:
                results.append(_checkpoint(directory, plan, point))
            except FileNotFoundError:
                if any((directory / f"{share:g}.{ext}").exists() for ext in ("csv", "json")):
                    invalid.append(f"{directory}: incomplete pair")
            except (OSError, KeyError, TypeError, ValueError) as error:
                invalid.append(f"{directory}: {error}")
        if invalid or not results or len({meta["sha256"] for _, meta in results}) != 1:
            problems.append(f"q={share:g}: " + ("; ".join(invalid) or ("conflicting copies" if results else "missing")))
        else:
            checked[share] = results[0]
    if problems:
        raise ValueError("Cannot publish an incomplete or conflicting profile:\n" + "\n".join(problems))
    if out.exists():
        raise ValueError(f"Choose a new reducer directory: {out}")
    analyze = inference.analyze_panel
    remaining = iter(plan["observed"])
    point_order = iter(plan["points"])
    pending = None

    def replay(call):
        meta = next(remaining, None)
        if meta is None or call != meta["call"]:
            raise ValueError("Stock observed optimizer starts or fit schedule changed")
        return _fit(bundle, meta["result"])

    def zero(prepared, seed, budget):
        return replay(_fit_call("zero", 0., [] if seed is None else [seed], None, budget))

    def jump(prepared, share, starts, nested, budget):
        return replay(_fit_call("jump", share, starts, nested, budget))

    def noise(panel, groups, residuals):
        nonlocal pending
        pending = next(point_order, None)
        if pending is None:
            raise ValueError("Stock profile requested unexpected quote noise")
        return _point_data(bundle, pending, diagnostics=True)[1]

    def draws(panel, share, generator, noise, max_nfev, seeds, jobs):
        if (pending is None or pending["share"] != share or pending["max_nfev"] != max_nfev
                or pending["generation"] != _generation(generator, noise) or _seed_plan(seeds) != plan["seeds"]):
            raise ValueError(f"Stock reducer inputs changed for q={share:g}")
        frame, meta = checked[share]
        return frame, meta["elapsed_seconds"], True

    def reduce(frame, config, **kwargs):
        panel = option_panel(frame, inference.OptionPanel)
        if (plan["stock_key"] != _checkpoint_key(kwargs["checkpoint"])
                or plan["panel_sha256"] != inference._panel_digest(panel, frame["group_id"])):
            raise ValueError("The verified stock inputs differ from the frozen plan")
        kwargs.update(checkpoint=draws, publish_null=None)
        with (patch.object(inference, "_fit_at_zero", zero), patch.object(inference, "_fit_jump", jump),
              patch.object(inference, "fit_quote_noise", noise)):
            summary, tables = analyze(frame, config, **kwargs)
        if (summary["profile_grid"] != plan["grid"] or next(remaining, None) is not None
                or next(point_order, None) is not None):
            raise ValueError("Stock reducer did not consume the full frozen profile")
        return summary, tables

    with patch.object(inference, "analyze_panel", reduce):
        run(out)
    write_checked(out / "profile_shards.json", dict(plan_sha256=json_digest(plan), stock_key=plan["stock_key"],
                  grid=plan["grid"], repetitions=len(plan["seeds"]),
                  points={f"{share:g}": meta for share, (_, meta) in checked.items()}))


def _export(bundle, output, shares):
    """Write only arrays needed by the requested workers, retaining complete plan identity."""
    _, plan = bundle
    points = {point["share"]: point for point in plan["points"]}
    if not shares or not set(shares) <= points.keys():
        raise ValueError("Export requires successful plan points")
    if output.exists():
        raise ValueError(f"Choose a new packet directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".profile-packet-", dir=output.parent) as temp:
        packet = Path(temp) / "packet"
        packet.mkdir()
        names = {"panel.npz"}
        for share in shares:
            point = points[share]
            names.update((point["noise"], plan["observed"][point["fit"]]["result"]["file"]))
        for name in names:
            shutil.copyfile(_file(bundle, name), packet / name)
        write_checked(packet / "plan.json", plan)
        packet.rename(output)
    size = sum(path.stat().st_size for path in output.iterdir())
    print(f"Worker packet: {size:,} bytes", flush=True)


@contextmanager
def _cuda(device, marker, jobs, telemetry):
    if device is None:
        if marker is not None:
            raise ValueError("This profile requires the validated CUDA runtime. Provide --cuda-device")
        yield None
        return
    if marker is None:
        raise ValueError("CUDA mode requires the CUDA provenance of the stock run")
    if marker["source_sha256"] != cuda_estimate.source_hashes():
        raise ValueError("Stock CUDA code differs from its validated source")
    hardware = cuda_estimate.device_metadata(device)
    if hardware != marker["hardware"]:
        raise ValueError("CUDA device/runtime differs from the frozen stock provenance")
    settings = dict(marker["settings"], device=device)
    multiprocessing.set_start_method("spawn")
    with cuda_estimate.cuda_projection(**settings) as stats:
        memory = marker.get("memory_per_process_mib")
        cuda_cli._limit_memory(memory, jobs + 1 if jobs > 1 else 1)
        telemetry.mkdir(parents=True, exist_ok=True)
        finish = cuda_cli._dispatch_log(stats, telemetry)
        os.environ[cuda_cli._WORKER_ENV] = json.dumps(dict(settings=settings, memory_mib=memory, telemetry=str(telemetry)))
        try:
            yield dict(marker, settings={key: value for key, value in settings.items() if key != "device"})
        finally:
            os.environ.pop(cuda_cli._WORKER_ENV)
            finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "export", "worker", "reduce"):
        command = commands.add_parser(name)
        command.add_argument("--bundle", type=Path, required=True)
        if name != "export":
            command.add_argument("--cuda-device", type=int)
        if name in ("prepare", "reduce"):
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--analysis-dir", type=Path, required=True)
            command.add_argument("--cache", type=Path)
            command.add_argument("--simulations-dir", type=Path)
            command.add_argument("--cpu", action="store_true",
                                 help="Use CPU for a separate profile with verified upstream CUDA artifacts")
        if name in ("worker", "export"):
            command.add_argument("--q", type=float, nargs="+", required=True)
        if name in ("worker", "export", "reduce"):
            command.add_argument("--out-dir", type=Path, required=True)
        if name == "worker":
            command.add_argument("--jobs", type=int, default=1)
            command.add_argument("--legacy-dir", type=Path)
        if name == "prepare":
            command.add_argument("--early-null", type=Path, help="write a q=0 worker packet as soon as the observed SV fit completes")
        if name == "reduce":
            command.add_argument("--part", type=Path, action="append", required=True)
    args = parser.parse_args(argv)
    try:
        path = args.bundle.resolve()
        if args.command == "export":
            _export((path, read_checked(path / "plan.json")), args.out_dir.resolve(), args.q)
            return
        if args.command == "worker":
            plan = read_checked(path / "plan.json")
            marker = plan["runtime"]["cuda"]
            workspace = args.out_dir.resolve()
        else:
            filename = args.analysis_dir / "cuda_provenance.json"
            marker = json.loads(filename.read_bytes()) if filename.is_file() else None
            workspace = path.parent
        if getattr(args, "jobs", 1) < 1:
            raise ValueError("--jobs must be positive")
        cpu = getattr(args, "cpu", False)
        if cpu and args.cuda_device is not None:
            raise ValueError("Choose one numerical backend for the profile")
        with _cuda(args.cuda_device, None if cpu else marker, getattr(args, "jobs", 1),
                   workspace / ".profile-cuda" / str(os.getpid())) as cuda:
            if args.command == "worker":
                _compute(_check_bundle(path, cuda), workspace, args.q, jobs=args.jobs, legacy=args.legacy_dir)
                return
            run = partial(inference.run_market, args.config.resolve(), args.analysis_dir.resolve(),
                          cache=args.cache, simulations=args.simulations_dir)
            if args.command == "prepare":
                plan = _freeze(path, cuda, run, early_null=args.early_null, stock_cuda=marker is not None)
                missing = sorted(set(plan["grid"]) - {point["share"] for point in plan["points"]})
                print(f"Frozen {len(plan['points'])} points × {len(plan['seeds'])} draws; "
                      f"stock observed fit failures: {missing}; checkpoint key {plan['stock_key']}", flush=True)
            else:
                bundle = _check_bundle(path, cuda)
                if tuple(bundle[1]["grid"]) != inference.SHARE_GRID or len(bundle[1]["seeds"]) != 200:
                    raise ValueError("Reduction requires a complete freeze of the registered grid and seeds")
                _reduce(bundle, args.part, run, out=args.out_dir.resolve())
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"BTC profile shards: {error}\n")


if __name__ == "__mp_main__" and cuda_cli._WORKER_ENV in os.environ:
    cuda_cli._activate_worker()
elif __name__ == "__main__":
    main()
