"""Calibrate the joint SVC restriction test (R7) on one archived market panel.

`joint_fit.joint_comparison` calibrates R7 and R9 together. Each of its draws
simulates option prices under the fitted SVC model, refits SVC and the free
joint SV model, and then fits SVJDC for R9 (with an option-only SVJD prefit when
a warm start was supplied). The R7 statistic of a draw uses only the SVC and
free SV refits. This module runs exactly those steps with the same seed stream,
so its R7 draws equal the first column of `joint_comparison`'s draws. R9 is not
computed here; jump presence on BTC is tested separately (`btc_jump_inference`).

Each completed draw is checkpointed, so an interrupted server run resumes
without repeating finished draws. The p-value follows `joint_fit._summarize_lr`:
failed draws count as exceedances and at least 90% must succeed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from .analysis_panel import load_analysis_panel
from .btc_jump_inference import _panel_digest
from .estimate import OptionPanel, _PreparedPanel, fit
from .fit_progress import read_checked, write_checked
from .joint_fit import _fit_prepared, _joint_sv_pair, _lr, _simulate_under_svc, _summarize_lr
from .run_analysis import option_panel, sha256
from .run_manifest import ROOT
from .vol_timeseries import fit_cir

SOURCES = ("analysis_panel.py", "estimate.py", "joint_fit.py", "pricing.py", "r7_calibration.py", "run_analysis.py",
           "vol_timeseries.py")


def _series(variance, dt):
    try:
        return fit_cir(variance, dt, compute_se=False)
    except ValueError:
        return None


def _draw(task):
    """R7 component of `joint_fit._bootstrap_draw` for one seed."""
    panel, dt, svc, seed, maxiter, max_nfev = task
    started = perf_counter()
    prepared = _PreparedPanel(panel)
    try:
        sampled = _PreparedPanel(_simulate_under_svc(prepared, dt, svc, seed))
        option = _fit_prepared(sampled, "SV", None, False, max_nfev)
        null, free = _joint_sv_pair(sampled, option, _series(option.variance, dt), dt, maxiter=maxiter)
        lr = _lr(null, free)
        detail = dict(null_success=bool(null.success), free_success=bool(free.success))
    except ArithmeticError as error:
        lr, detail = np.nan, dict(error=repr(error))
    return dict(lr=float(lr) if np.isfinite(lr) else None, seconds=perf_counter() - started, **detail)


def _load(config_path, cache, analysis_dir):
    config = yaml.safe_load(config_path.read_bytes())
    manifest = json.loads((analysis_dir / "analysis_manifest.json").read_bytes())
    recorded = manifest["input_sha256"]
    checked = {}
    for path in sorted(cache.glob("*")):
        if path.suffix not in (".parquet", ".json"):
            continue
        key = next((name for name in recorded if name.endswith("/" + path.name) and "cache" in name), None)
        if key is not None:
            digest = sha256(path)
            if digest != recorded[key]:
                raise ValueError(f"{path} differs from the input of {analysis_dir.name} ({key})")
            checked[key] = digest
    if not any(name.endswith("deribit_trades.parquet") for name in checked):
        raise ValueError("The trade cache of the published analysis was not found")
    config_key = config_path.relative_to(ROOT).as_posix()
    if recorded.get(config_key) != sha256(config_path):
        raise ValueError("The configuration differs from the published analysis")
    frame = load_analysis_panel(cache, config_path, forward_method=config["sample"]["forward"]["primary"]).panel
    panel = option_panel(frame, OptionPanel)
    table2 = pd.read_csv(analysis_dir / "table2.csv").set_index("model")
    return config, panel, frame, table2, checked


def run(config_path, cache, analysis_dir, out, *, repetitions=199, workers=1, maxiter=550, max_nfev=150, limit=None):
    config, panel, frame, table2, checked = _load(config_path, cache, analysis_dir)
    prepared = _PreparedPanel(panel)
    digest = _panel_digest(panel, frame["group_id"])
    if len(frame) != int(table2.loc["SV", "n_trades"]) or prepared.ndays != int(table2.loc["SV", "n_wednesdays"]):
        raise ValueError("The rebuilt panel differs in size from the published Table 2")
    dt = np.diff(prepared.days).astype(int) / config["sample"]["year_basis_days"]
    out.mkdir(parents=True, exist_ok=True)
    draws_dir = out / "draws"
    draws_dir.mkdir(exist_ok=True)
    sources = {name: sha256(ROOT / "src" / name) for name in SOURCES}
    observed_path = out / "observed.json"
    identity = dict(run_id=analysis_dir.name, config_sha256=sha256(config_path), panel_sha256=digest,
                    cache_sha256=checked, source_sha256=sources, seed=config["seed"], repetitions=repetitions,
                    maxiter=maxiter, max_nfev=max_nfev)
    if observed_path.exists():
        observed = read_checked(observed_path)
        if observed["identity"] != identity:
            raise ValueError("Existing checkpoints belong to another panel, source or design")
        svc_state = observed["svc_state"]
    else:
        started = perf_counter()
        option = fit(panel, "SV", compute_se=False)
        published = float(table2.loc["SV", "lnL"])
        if not option.success or abs(option.loglik - published) > 0.05:
            raise ValueError(f"SV warm start {option.loglik:.4f} differs from the published {published:.4f}")
        svc, free = _joint_sv_pair(prepared, option, _series(option.variance, dt), dt, maxiter=maxiter)
        statistic = _lr(svc, free)
        if not np.isfinite(statistic):
            raise ValueError("The observed joint fits did not converge")
        svc_state = dict(params={k: float(v) for k, v in asdict(svc.params).items()}, physical=list(map(float, svc.physical_params)),
                         variance=svc.variance.tolist(), option_noise_sd=float(svc.option_noise_sd))
        observed = dict(identity=identity, statistic_r7=float(statistic), sv_option_loglik=float(option.loglik),
                        svc_state=svc_state, seconds=perf_counter() - started,
                        fits=[dict(model=value.model, option_loglik=float(value.option_loglik),
                                   cir_loglik=float(value.cir_loglik), joint_loglik=float(value.loglik),
                                   success=bool(value.success), iterations=int(value.niter),
                                   alpha=float(value.physical_params[0]), beta=float(value.physical_params[1]),
                                   sigma_v=float(value.physical_params[2]),
                                   option_sigma_v=float(value.params.sigma_v)) for value in (svc, free)])
        write_checked(observed_path, observed)
        print(f"Observed R7 LR {statistic:.4f} ({observed['seconds']:.0f} s)", flush=True)
    svc = _restore_svc(prepared, dt, svc_state)
    seeds = np.random.SeedSequence(config["seed"]).spawn(repetitions)
    pending = [index for index in range(repetitions) if not (draws_dir / f"{index:03d}.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    done_before = sum((draws_dir / f"{index:03d}.json").exists() for index in range(repetitions))
    print(f"{done_before} draws on disk, running {len(pending)} with {workers} workers", flush=True)
    tasks = {index: (panel, dt, svc, seeds[index], maxiter, max_nfev) for index in pending}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_draw, task): index for index, task in tasks.items()}
        for done, future in enumerate(as_completed(futures), 1):
            index = futures[future]
            record = future.result() | dict(draw=index, identity_sha256=sha256(observed_path))
            write_checked(draws_dir / f"{index:03d}.json", record)
            print(f"draw {index}: LR {record['lr']} ({record['seconds']:.0f} s) [{done}/{len(tasks)}]", flush=True)
    return summarize(out, repetitions)


def _restore_svc(prepared, dt, state):
    """Rebuild the observed SVC fit used to simulate the bootstrap panels."""
    from types import SimpleNamespace
    from .pricing import BatesParams

    return SimpleNamespace(params=BatesParams(**state["params"]), physical_params=tuple(state["physical"]),
                           variance=np.asarray(state["variance"]), option_noise_sd=state["option_noise_sd"])


def summarize(out, repetitions):
    observed = read_checked(out / "observed.json")
    identity_digest = sha256(out / "observed.json")
    draws = np.full(repetitions, np.nan)
    present = 0
    for index in range(repetitions):
        path = out / "draws" / f"{index:03d}.json"
        if path.exists():
            record = read_checked(path)
            if record["identity_sha256"] != identity_digest or record["draw"] != index:
                raise ValueError(f"{path} belongs to another observed fit")
            present += 1
            draws[index] = record["lr"] if record["lr"] is not None else np.nan
    if present < repetitions:
        result = dict(status="incomplete", completed_draws=present, repetitions=repetitions,
                      statistic_r7=observed["statistic_r7"])
    else:
        summary = _summarize_lr(observed["statistic_r7"], draws, df=2)
        result = dict(status="ok" if np.isfinite(summary.p_value) else "insufficient_successful_draws",
                      statistic_r7=observed["statistic_r7"], repetitions=repetitions,
                      successful_draws=int(np.isfinite(draws).sum()),
                      exceedances=int(np.count_nonzero(draws[np.isfinite(draws)] >= observed["statistic_r7"] - 1e-9)),
                      p_bootstrap=float(summary.p_value) if np.isfinite(summary.p_value) else None,
                      p_chi2_2_diagnostic=float(summary.p_chi2),
                      mc_interval=[float(value) for value in summary.mc_interval],
                      null_lr_quantiles={f"q{int(q * 100)}": float(np.nanquantile(draws, q)) for q in (.5, .9, .95, .99)})
    result["identity"] = observed["identity"]
    result["observed_sha256"] = identity_digest
    write_checked(out / "r7_summary.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "identity"}, indent=1), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=199, help="joint_fit's registered default")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Run at most this many pending draws (timing probe)")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    if args.summarize_only:
        summarize(args.out_dir, args.repetitions)
        return
    run(args.config.resolve(), args.cache.resolve(), args.analysis_dir.resolve(), args.out_dir.resolve(),
        repetitions=args.repetitions, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
