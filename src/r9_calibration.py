"""Calibrate the joint jump test (R9: SVC null against SVJDC) on one archived market panel.

R9 = 2 * (lnL SVJDC - lnL SVC) asks whether jumps are needed once the option
variance parameters must also describe the inferred variance path (the time-series
restriction of Bates 1996, Section 4). `joint_fit.joint_comparison` calibrates R7
and R9 together. With an option-only SVJD warm start (as `forward_sensitivity`
passes it), each of its draws simulates option prices under the fitted SVC, fits
option-only SV and SVJD, refits SVC and the free joint SV model, and then fits
SVJDC from three starts. This module runs exactly those steps, in the same order
and with the same `SeedSequence(seed).spawn(repetitions)` stream, so its R9 draws
equal the second column of `joint_comparison`'s draws. The first column (R7)
comes out of the same refits and is kept as a by-product; `r7_calibration` stays
the R7 module.

The observed step is split in two. The SVC fit (option-only SV, CIR start, SVC
and free SV) is computed before any draw because the draws simulate under it.
The jump side (option-only SVJD, checked against the published Table 2, and the
SVJDC fit from its three starts) does not affect the draws and runs as one more
pool task next to them. Every completed unit is checkpointed, so an interrupted
server run resumes without repeating finished work. The p-value follows
`joint_fit._summarize_lr` without a chi-square reference: both jump-mark
parameters are unidentified under the null. Failed draws count as exceedances
and at least 90% must succeed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import scipy

from .btc_jump_inference import _panel_digest
from .estimate import _PreparedPanel, _fit_prepared, fit
from .fit_progress import read_checked, write_checked
from .joint_fit import _joint_svjdc, _joint_sv_pair, _lr, _simulate_under_svc, _summarize_lr, _validate_warm_start
from .pricing import BatesParams, jump_variance
from .r7_calibration import _load, _series
from .run_analysis import sha256
from .run_manifest import ROOT

SOURCES = ("analysis_panel.py", "estimate.py", "joint_fit.py", "pricing.py", "r7_calibration.py",
           "r9_calibration.py", "run_analysis.py", "vol_timeseries.py")
RUN_ID = "cuda-btc-comparison-20261204"
NULL_FILE, JUMP_FILE, SUMMARY_FILE, MANIFEST_FILE = (
    "observed_null.json", "observed_jump.json", "r9_summary.json", "r9_manifest.json")
PUBLISHED_TOLERANCE = .05


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _option_record(result):
    return dict(model=result.model, loglik=_finite(result.loglik), success=bool(result.success),
                nfev=int(result.nfev), at_bounds=list(result.at_bounds),
                params={name: float(value) for name, value in asdict(result.params).items()})


def _joint_record(result):
    params = result.params
    record = dict(model=result.model, joint_loglik=_finite(result.loglik), option_loglik=_finite(result.option_loglik),
                  cir_loglik=_finite(result.cir_loglik), success=bool(result.success), iterations=int(result.niter),
                  message=result.message, at_bounds=list(result.at_bounds),
                  alpha=float(result.alpha_physical), beta=float(result.beta_physical),
                  sigma_v=float(result.sigma_v_physical),
                  params={name: float(value) for name, value in asdict(params).items()})
    if result.model == "SVJDC":
        jump = float(jump_variance(params))
        record.update(sqrt_vjump=float(np.sqrt(jump)),
                      jump_share=float(jump / (jump + params.alpha / params.beta)) if params.beta > 0 else None)
    return record


def _null_state(svc):
    """Everything the draws and the SVJDC starts read from the observed SVC fit."""
    return dict(params={k: float(v) for k, v in asdict(svc.params).items()},
                physical=list(map(float, svc.physical_params)), variance=svc.variance.tolist(),
                option_noise_sd=float(svc.option_noise_sd), joint_loglik=float(svc.loglik), success=bool(svc.success))


def _restore_null(state):
    """Rebuild the observed SVC fit; JSON floats round-trip exactly."""
    return SimpleNamespace(params=BatesParams(**state["params"]), physical_params=tuple(state["physical"]),
                           variance=np.asarray(state["variance"], dtype=float),
                           option_noise_sd=state["option_noise_sd"], loglik=state["joint_loglik"],
                           success=state["success"])


def observed_null(panel, dt, *, maxiter=550, max_nfev=150, published_sv=None):
    """Option-only SV fit, then SVC and free joint SV, as `joint_comparison` does for its point estimate.

    `forward_sensitivity` passes `fit(panel, "SV", compute_se=False)` as the SV warm start; without one
    `joint_comparison` computes the same fit through `_fit_prepared`.
    """
    started = perf_counter()
    option = fit(panel, "SV", compute_se=False, max_nfev=max_nfev)
    if published_sv is not None and (not option.success or abs(option.loglik - published_sv) > PUBLISHED_TOLERANCE):
        raise ValueError(f"SV warm start {option.loglik:.4f} differs from the published {published_sv:.4f}")
    prepared = _PreparedPanel(panel)
    svc, free = _joint_sv_pair(prepared, option, _series(option.variance, dt), dt, maxiter=maxiter)
    return option, svc, free, perf_counter() - started


def observed_jump(task):
    """Option-only SVJD warm start and the observed SVJDC fit (`_fit_models` with a supplied SVJD fit)."""
    panel, dt, svc, maxiter, max_nfev = task
    wall, cpu = perf_counter(), process_time()
    option = fit(panel, "SVJD", compute_se=False, max_nfev=max_nfev)
    option_seconds = perf_counter() - wall
    prepared = _PreparedPanel(panel)
    _validate_warm_start(panel, prepared.days, option, "SVJD")
    # forward_sensitivity supplies the SVJD warm start only for a successful, finite fit.
    warm = option if option.success and np.isfinite(option.loglik) else None
    jump = _joint_svjdc(prepared, dt, svc, warm, maxiter)
    return dict(option=_option_record(option), svjdc=_joint_record(jump), statistic_r9=_finite(_lr(svc, jump)),
                warm_start_used=warm is not None,
                seconds=dict(svjd_option=option_seconds, svjdc=perf_counter() - wall - option_seconds,
                             total=perf_counter() - wall),
                cpu_seconds=process_time() - cpu)


def _draw(task):
    """`joint_fit._bootstrap_draw` for one seed, step by step with timings and fit diagnostics.

    The steps and their order are those of `joint_fit._fit_models(sampled, dt, None, None,
    use_jump_warm_start, ...)`. An arithmetic failure anywhere loses both statistics, as there.
    """
    panel, dt, svc, seed, use_jump_warm_start, maxiter, max_nfev = task
    wall, cpu = perf_counter(), process_time()
    seconds, fits = {}, {}
    clock = perf_counter()

    def lap(name):
        nonlocal clock
        now = perf_counter()
        seconds[name] = now - clock
        clock = now

    prepared = _PreparedPanel(panel)
    detail = {}
    try:
        sampled = _PreparedPanel(_simulate_under_svc(prepared, dt, svc, seed))
        lap("simulate")
        sv_fit = _fit_prepared(sampled, "SV", None, False, max_nfev)
        fits["sv_option"] = dict(loglik=_finite(sv_fit.loglik), success=bool(sv_fit.success))
        lap("sv_option")
        svjd_fit = None
        if use_jump_warm_start:
            svjd_fit = _fit_prepared(sampled, "SVJD", None, False, max_nfev)
            fits["svjd_option"] = dict(loglik=_finite(svjd_fit.loglik), success=bool(svjd_fit.success))
            lap("svjd_option")
        series = _series(sv_fit.variance, dt)
        null, free = _joint_sv_pair(sampled, sv_fit, series, dt, maxiter=maxiter)
        lap("svc_and_free_sv")
        jump = _joint_svjdc(sampled, dt, null, svjd_fit, maxiter)
        lap("svjdc")
        for name, value in (("svc", null), ("sv_unrestricted", free), ("svjdc", jump)):
            fits[name] = dict(joint_loglik=_finite(value.loglik), success=bool(value.success),
                              iterations=int(value.niter), at_bounds=list(value.at_bounds))
        fits["svjdc"].update(lam=float(jump.params.lam), kbar=float(jump.params.kbar),
                             delta=float(jump.params.delta))
        r7, r9 = _lr(null, free), _lr(null, jump)
        detail["cir_start"] = series is not None
    except ArithmeticError as error:
        r7 = r9 = np.nan
        detail["error"] = repr(error)
    seconds["total"] = perf_counter() - wall
    return dict(r9=_finite(r9), r7=_finite(r7), fits=fits, seconds=seconds, cpu_seconds=process_time() - cpu,
                **detail)


def _shard(text):
    index, count = map(int, text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("--shard expects K/N with 0 <= K < N")
    return index, count


def calibrate(panel, dt, identity, out, *, published_sv=None, published_svjd=None, repetitions=199, workers=1,
              maxiter=550, max_nfev=150, limit=None, shard=(0, 1)):
    """Observed fits, checkpointed draws and the summary for one prepared panel."""
    if identity.get("jump_warm_start") is not True:
        raise ValueError("R9 mirrors joint_comparison with a supplied SVJD warm start (forward_sensitivity)")
    out.mkdir(parents=True, exist_ok=True)
    draws_dir = out / "draws"
    draws_dir.mkdir(exist_ok=True)
    null_path, jump_path = out / NULL_FILE, out / JUMP_FILE
    shard_index, shard_count = shard
    if null_path.exists():
        observed = read_checked(null_path)
        if observed["identity"] != identity:
            raise ValueError("Existing checkpoints belong to another panel, source or design")
    elif shard_index != 0:
        # Draw records name the exact observed file; another machine's refit would not merge.
        raise ValueError(f"Copy {NULL_FILE} written by shard 0 into {out} before starting shard {shard_index}")
    else:
        option, svc, free, seconds = observed_null(panel, dt, maxiter=maxiter, max_nfev=max_nfev,
                                                   published_sv=published_sv)
        if not svc.success or not np.isfinite(svc.loglik):
            raise ValueError("The observed SVC fit did not converge; R9 has no null fit")
        observed = dict(identity=identity, sv_option=_option_record(option), published_sv_lnl=published_sv,
                        svc_state=_null_state(svc), fits=[_joint_record(svc), _joint_record(free)],
                        statistic_r7=_finite(_lr(svc, free)), seconds=seconds)
        write_checked(null_path, observed)
        print(f"Observed SVC lnL {svc.loglik:.4f}, R7 {observed['statistic_r7']} ({seconds:.0f} s)", flush=True)
    null_sha = sha256(null_path)
    svc = _restore_null(observed["svc_state"])
    seeds = np.random.SeedSequence(identity["seed"]).spawn(repetitions)
    pending = [index for index in range(repetitions)
               if index % shard_count == shard_index and not (draws_dir / f"{index:03d}.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    run_jump = shard_index == 0 and not jump_path.exists()
    done_before = sum((draws_dir / f"{index:03d}.json").exists() for index in range(repetitions))
    print(f"{done_before} draws on disk, running {len(pending)} draws"
          f"{' and the observed SVJDC fit' if run_jump else ''} with {workers} workers", flush=True)
    tasks = []
    if run_jump:
        tasks.append(("observed", observed_jump, (panel, dt, svc, maxiter, max_nfev)))
    tasks += [(index, _draw, (panel, dt, svc, seeds[index], True, maxiter, max_nfev))
              for index in pending]

    def record(key, result, done):
        if key == "observed":
            check = (published_svjd is not None and result["option"]["success"]
                     and result["option"]["loglik"] is not None
                     and abs(result["option"]["loglik"] - published_svjd) <= PUBLISHED_TOLERANCE)
            payload = result | dict(identity_sha256=null_sha, published_svjd_lnl=published_svjd,
                                    published_svjd_check=bool(check) if published_svjd is not None else None)
            write_checked(jump_path, payload)
            note = "" if check or published_svjd is None else " [SVJD option fit differs from the published Table 2]"
            print(f"observed: SVJD lnL {result['option']['loglik']}, R9 {result['statistic_r9']} "
                  f"({result['seconds']['total']:.0f} s){note} [{done}/{len(tasks)}]", flush=True)
            return
        write_checked(draws_dir / f"{key:03d}.json", result | dict(draw=key, identity_sha256=null_sha))
        print(f"draw {key}: R9 {result['r9']}, R7 {result['r7']} ({result['seconds']['total']:.0f} s)"
              f" [{done}/{len(tasks)}]", flush=True)

    if workers == 1:
        for done, (key, function, task) in enumerate(tasks, 1):
            record(key, function(task), done)
    else:
        failures = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(function, task): key for key, function, task in tasks}
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    result = future.result()
                except Exception as error:  # keep checkpointing the other units, then fail
                    failures.append(futures[future])
                    print(f"{futures[future]}: failed with {error!r} [{done}/{len(tasks)}]", flush=True)
                    continue
                record(futures[future], result, done)
        if failures:
            raise RuntimeError(f"Units {failures} failed; rerun the same command to retry them")
    return summarize(out, repetitions)


def _read_draws(out, repetitions, null_sha):
    records = {}
    for index in range(repetitions):
        path = out / "draws" / f"{index:03d}.json"
        if path.exists():
            record = read_checked(path)
            if record["identity_sha256"] != null_sha or record["draw"] != index:
                raise ValueError(f"{path} belongs to another observed fit")
            records[index] = record
    return records


def _lr_summary(statistic, draws, *, df=None):
    summary = _summarize_lr(statistic if statistic is not None else np.nan, draws, df=df)
    valid = draws[np.isfinite(draws)]
    result = dict(statistic=statistic, successful_draws=int(valid.size), failed_draws=int(draws.size - valid.size),
                  exceedances=int(np.count_nonzero(valid >= statistic - 1e-9)) if statistic is not None else None,
                  p_bootstrap=_finite(summary.p_value),
                  mc_interval=[_finite(value) for value in summary.mc_interval],
                  null_lr_quantiles={f"q{int(q * 100)}": float(np.quantile(valid, q)) for q in (.5, .9, .95, .99)}
                  if valid.size else None)
    if df is not None:
        result[f"p_chi2_{df}_diagnostic"] = _finite(summary.p_chi2)
    return result


def _r7_crosscheck(r7_dir, observed, records):
    """Compare the by-product R7 draws with the separate R7 module on the same observed SVC."""
    path = r7_dir / "observed.json"
    if not path.exists():
        return None
    r7_observed = read_checked(path)
    state = observed["svc_state"]
    same_svc = all(r7_observed["svc_state"][key] == state[key] for key in ("params", "physical", "variance",
                                                                           "option_noise_sd"))
    differences, compared, mismatched = [], 0, []
    r7_sha = sha256(path)
    for index, record in records.items():
        other = r7_dir / "draws" / f"{index:03d}.json"
        if not other.exists():
            continue
        r7_record = read_checked(other)
        if r7_record.get("identity_sha256") != r7_sha:
            continue
        compared += 1
        if (record["r7"] is None) != (r7_record["lr"] is None):
            mismatched.append(index)
        elif record["r7"] is not None:
            differences.append(abs(record["r7"] - r7_record["lr"]))
            if differences[-1] > 1e-6:
                mismatched.append(index)
    return dict(r7_observed_sha256=r7_sha, same_observed_svc=bool(same_svc),
                observed_r7_difference=(abs(r7_observed["statistic_r7"] - observed["statistic_r7"])
                                        if observed["statistic_r7"] is not None else None),
                compared_draws=compared, max_abs_difference=max(differences) if differences else None,
                mismatched_draws=mismatched)


def summarize(out, repetitions, *, r7_dir=None):
    null_path, jump_path = out / NULL_FILE, out / JUMP_FILE
    observed = read_checked(null_path)
    null_sha = sha256(null_path)
    jump = read_checked(jump_path) if jump_path.exists() else None
    if jump is not None and jump["identity_sha256"] != null_sha:
        raise ValueError(f"{jump_path} belongs to another observed SVC fit")
    records = _read_draws(out, repetitions, null_sha)
    r9 = np.array([records[i]["r9"] if i in records and records[i]["r9"] is not None else np.nan
                   for i in range(repetitions)])
    r7 = np.array([records[i]["r7"] if i in records and records[i]["r7"] is not None else np.nan
                   for i in range(repetitions)])
    statistic = jump["statistic_r9"] if jump is not None else None
    if len(records) < repetitions or jump is None:
        status = "incomplete"
    elif not jump["warm_start_used"]:
        status = "observed_svjd_option_failed"
    elif jump["published_svjd_check"] is False:
        status = "observed_svjd_differs_from_published"
    elif statistic is None:
        status = "observed_r9_unavailable"
    else:
        status = None
    result = dict(status=status, repetitions=repetitions, completed_draws=len(records),
                  statistic_r9=statistic, statistic_r7=observed["statistic_r7"])
    if status is None or len(records) == repetitions:
        r9_summary = _lr_summary(statistic, r9) if statistic is not None else None
        if status is None:
            result["status"] = "ok" if r9_summary["p_bootstrap"] is not None else "insufficient_successful_draws"
        result["r9"] = r9_summary
        result["r7_byproduct"] = _lr_summary(observed["statistic_r7"], r7, df=2) if observed["statistic_r7"] is not None else None
    if records:
        svjdc = [r["fits"]["svjdc"] for r in records.values() if "svjdc" in r.get("fits", {})]
        stages = sorted({name for r in records.values() for name in r["seconds"]})
        result["draw_diagnostics"] = dict(
            arithmetic_errors=sum("error" in r for r in records.values()),
            svc_failed=sum(not r["fits"].get("svc", {}).get("success", False) for r in records.values()),
            svjdc_failed=sum(not fit_["success"] for fit_ in svjdc),
            svjdc_zero_intensity=sum(fit_["lam"] == 0 for fit_ in svjdc),
            r9_zero=int(np.count_nonzero(r9 == 0)),
            median_seconds={name: float(np.median([r["seconds"][name] for r in records.values()
                                                   if name in r["seconds"]])) for name in stages},
            median_cpu_seconds=float(np.median([r["cpu_seconds"] for r in records.values()])),
            total_cpu_hours=float(sum(r["cpu_seconds"] for r in records.values()) / 3600))
    if jump is not None:
        result["observed"] = dict(svc=observed["fits"][0], svjdc=jump["svjdc"], svjd_option=jump["option"],
                                  published_svjd_lnl=jump["published_svjd_lnl"],
                                  published_svjd_check=jump["published_svjd_check"])
    r7_dir = r7_dir if r7_dir is not None else out.parent / "r7_calibration"
    result["r7_module_crosscheck"] = _r7_crosscheck(r7_dir, observed, records) if r7_dir.is_dir() else None
    result["identity"] = observed["identity"]
    result["observed_null_sha256"] = null_sha
    result["observed_jump_sha256"] = sha256(jump_path) if jump is not None else None
    write_checked(out / SUMMARY_FILE, result)
    _write_manifest(out, observed["identity"], repetitions)
    shown = {key: value for key, value in result.items() if key not in ("identity", "observed")}
    print(json.dumps(shown, indent=1), flush=True)
    return result


def _write_manifest(out, identity, repetitions):
    outputs = {name: sha256(out / name) for name in (NULL_FILE, JUMP_FILE, SUMMARY_FILE) if (out / name).exists()}
    outputs |= {f"draws/{path.name}": sha256(path) for path in sorted((out / "draws").glob("*.json"))}
    manifest = dict(
        run_id=identity["run_id"], test="R9: joint SVC null against SVJDC (jumps given the time-series restriction)",
        written_at_utc=datetime.now(timezone.utc).isoformat(), repetitions=repetitions, seed=identity["seed"],
        input_sha256=dict(config=identity["config_sha256"], panel=identity["panel_sha256"],
                          cache=identity["cache_sha256"], published=identity.get("published_sha256")),
        source_sha256=identity["source_sha256"], output_sha256=outputs,
        platform=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                      machine=platform.machine(), system=platform.system(),
                      blas_threads={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                          "MKL_NUM_THREADS")}),
        command=" ".join(sys.argv))
    write_checked(out / MANIFEST_FILE, manifest)


def run(config_path, cache, analysis_dir, out, *, repetitions=199, workers=1, maxiter=550, max_nfev=150, limit=None,
        shard=(0, 1)):
    config, panel, frame, table2, checked = _load(config_path, cache, analysis_dir)
    prepared = _PreparedPanel(panel)
    for model in ("SV", "SVJD"):
        if len(frame) != int(table2.loc[model, "n_trades"]) or prepared.ndays != int(table2.loc[model, "n_wednesdays"]):
            raise ValueError(f"The rebuilt panel differs in size from the published Table 2 ({model})")
    dt = np.diff(prepared.days).astype(int) / config["sample"]["year_basis_days"]
    published = {name: sha256(analysis_dir / name) for name in ("analysis_manifest.json", "table2.csv")}
    identity = dict(run_id=analysis_dir.name, config_sha256=sha256(config_path),
                    panel_sha256=_panel_digest(panel, frame["group_id"]), cache_sha256=checked,
                    published_sha256=published, source_sha256={name: sha256(ROOT / "src" / name) for name in SOURCES},
                    seed=config["seed"], repetitions=repetitions, maxiter=maxiter, max_nfev=max_nfev,
                    jump_warm_start=True, n_trades=len(frame), n_wednesdays=int(prepared.ndays))
    return calibrate(panel, dt, identity, out, published_sv=float(table2.loc["SV", "lnL"]),
                     published_svjd=float(table2.loc["SVJD", "lnL"]), repetitions=repetitions, workers=workers,
                     maxiter=maxiter, max_nfev=max_nfev, limit=limit, shard=shard)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "cache")
    parser.add_argument("--analysis-dir", type=Path, default=ROOT / "results" / RUN_ID)
    parser.add_argument("--out-dir", type=Path, help="Default: <analysis-dir>/r9_calibration")
    parser.add_argument("--repetitions", type=int, default=199, help="joint_fit's registered default")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Run at most this many pending draws (0: observed fits only)")
    parser.add_argument("--shard", type=_shard, default=(0, 1),
                        help="K/N: run draws with index %% N == K; the observed SVJDC fit runs on shard 0")
    parser.add_argument("--r7-dir", type=Path, help="R7 module output to cross-check (default: sibling r7_calibration)")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    out = (args.out_dir or args.analysis_dir / "r9_calibration").resolve()
    if args.summarize_only:
        summarize(out, args.repetitions, r7_dir=args.r7_dir.resolve() if args.r7_dir else None)
        return
    run(args.config.resolve(), args.cache.resolve(), args.analysis_dir.resolve(), out, repetitions=args.repetitions,
        workers=args.workers, limit=args.limit, shard=args.shard)


if __name__ == "__main__":
    main()
