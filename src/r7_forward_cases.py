"""Calibrate the joint SVC test (R7) for the four registered forwards and both supports.

`r7_calibration` calibrates R7 on the primary forward panel. This driver runs
its observed fit and its draws (`r7_calibration._draw` with
`SeedSequence(config seed).spawn(repetitions)`) on the eight cases of
`forward_sensitivity.CASES`. The case panels are built as in `forward_points`:
`forward_sensitivity.build_panels`, then `_support`. Method-specific support
uses the whole panel of a forward. Common support keeps the trades that all four
forwards price, in the primary panel's order. All requested cases share one
process pool. Observed fits are scheduled first and the largest panels' draws
before the small ones, so a many-core server stays busy until the tail.

The primary forward on its own support keeps `r7_calibration`'s panel loader,
Table 2 size and SV checks and identity unchanged. Its directory is
interchangeable with an `r7_calibration` output (`--primary-dir`). The other
seven cases have no published Table 2 row. Their identity adds the forward
method, the support, the panel size and the hashes of the forward amendment
and the panel-construction code. Every completed observed fit and draw is a
checked JSON file, so an interrupted run resumes without repeating them.

Run as a script, the driver limits BLAS and OpenMP to one thread per process
before NumPy loads, unless those variables are already set: each pool worker
runs one fit, and 128 workers that each start a BLAS pool per core would
oversubscribe the server. Pool workers inherit the environment under fork,
forkserver and spawn. The manifest records the four variables.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
import fcntl
import heapq
import json
import os
from pathlib import Path
from time import perf_counter

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# One single-threaded fit per pool worker. Must run before NumPy starts its BLAS pool.
if __name__ == "__main__":
    for variable in THREAD_VARIABLES:
        os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
import yaml

from . import forward_sensitivity as fs
from . import r7_calibration as r7
from .btc_jump_inference import _panel_digest
from .estimate import OptionPanel, _PreparedPanel, fit
from .fit_progress import read_checked, write_checked
from .joint_fit import _joint_sv_pair, _lr
from .run_analysis import option_panel, sha256, verify_forward_audit, verify_preregistration

ALIASES = {"primary": fs.PRIMARY, "nearest": fs.NEAREST, "parity": fs.PARITY, "iv": fs.IV}
PRIMARY_CASE = (fs.PRIMARY, "method_specific")
CASE_SOURCES = ("forward_audit.py", "forward_sensitivity.py", "r7_forward_cases.py")
SUMMARY_TABLE = "r7_cases.csv"


@dataclass
class Case:
    method: str
    support: str
    directory: Path
    panel: OptionPanel | None
    n_trades: int
    n_wednesdays: int
    n_cells: int
    panel_sha256: str | None
    identity: dict | None
    published_sv_loglik: float | None = None
    status: str = "pending"
    error: str | None = None

    @property
    def name(self):
        return case_name(self.method, self.support)


def case_name(method, support):
    return f"{method}__{support}"


def select_cases(methods, supports):
    """Registered (method, support) pairs in `forward_sensitivity.CASES` order."""
    methods = set(fs.METHODS if "all" in methods else (ALIASES.get(name, name) for name in methods))
    supports = set(fs.SUPPORTS if "all" in supports else supports)
    if not methods <= set(fs.METHODS) or not supports <= set(fs.SUPPORTS):
        raise ValueError("Unknown forward method or support")
    return [case for case in fs.CASES if case[0] in methods and case[1] in supports]


def _verify_forward(config_path, cache, analysis_dir):
    """The input checks of `forward_points` that concern the forward panels."""
    return (verify_preregistration(config_path, fs.ROOT)
            | verify_forward_audit(analysis_dir / "forward_audit", cache, fs.ROOT, config_path))


def _shape(panel):
    """Distinct Wednesdays and distinct (maturity, day, strike) pricing cells."""
    days, row_day = np.unique(panel.day, return_inverse=True)
    cells = np.unique(np.column_stack((panel.maturity, row_day, panel.strike_over_forward)), axis=0)
    return len(days), len(cells)


def load_cases(config_path, cache, analysis_dir, out, cases, *, repetitions=199, maxiter=550, max_nfev=150,
               primary_dir=None):
    """Verify the inputs and build one panel and identity per requested case."""
    config, legacy_panel, legacy_frame, table2, checked = r7._load(config_path, cache, analysis_dir)
    legacy_digest = _panel_digest(legacy_panel, legacy_frame["group_id"])
    base = dict(run_id=analysis_dir.name, config_sha256=sha256(config_path), cache_sha256=checked,
                source_sha256={name: sha256(r7.ROOT / "src" / name) for name in r7.SOURCES},
                seed=config["seed"], repetitions=repetitions, maxiter=maxiter, max_nfev=max_nfev)
    inputs = {config_path, analysis_dir / "analysis_manifest.json", analysis_dir / "table2.csv",
              *(r7.ROOT / "src" / name for name in (*r7.SOURCES, *CASE_SOURCES))}
    frames = common = extra = None
    if any(case != PRIMARY_CASE for case in cases):
        inputs |= _verify_forward(config_path, cache, analysis_dir)
        amendment_path = fs.ROOT / fs.AMENDMENT
        amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
        frames, _, common = fs._support(fs.build_panels(config, config_path, cache, amendment))
        own = frames[fs.PRIMARY]
        if _panel_digest(option_panel(own, OptionPanel), own["group_id"]) != legacy_digest:
            raise ValueError("The forward-sensitivity primary panel differs from the R7 primary panel")
        inputs.add(amendment_path)
        extra = dict(n_common_trades=len(common), forward_amendment_sha256=sha256(amendment_path),
                     case_source_sha256={name: sha256(r7.ROOT / "src" / name) for name in CASE_SOURCES})
    selected = []
    for method, support in cases:
        directory = out / case_name(method, support)
        if (method, support) == PRIMARY_CASE:
            ndays, cells = _shape(legacy_panel)
            if len(legacy_frame) != int(table2.loc["SV", "n_trades"]) or ndays != int(table2.loc["SV", "n_wednesdays"]):
                raise ValueError("The rebuilt panel differs in size from the published Table 2")
            # Exactly the identity of r7_calibration.run, so its checkpoints stay valid.
            selected.append(Case(method, support, primary_dir or directory, legacy_panel, len(legacy_frame), ndays,
                                 cells, legacy_digest, base | dict(panel_sha256=legacy_digest),
                                 published_sv_loglik=float(table2.loc["SV", "lnL"])))
            continue
        frame = frames[method] if support == "method_specific" else frames[method].loc[common]
        if frame["date"].nunique() < 5:
            selected.append(Case(method, support, directory, None, len(frame), int(frame["date"].nunique()), 0, None,
                                 None, status="insufficient_sample",
                                 error="joint fits need at least five distinct trading days"))
            continue
        panel = option_panel(frame, OptionPanel)
        digest = _panel_digest(panel, frame["group_id"])
        ndays, cells = _shape(panel)
        identity = base | dict(panel_sha256=digest, forward_method=method, support=support, n_trades=len(frame),
                               n_wednesdays=ndays) | extra
        selected.append(Case(method, support, directory, panel, len(frame), ndays, cells, digest, identity))
    return config, selected, inputs, checked


def _observe(task):
    """The observed SV warm start and joint SVC / free SV fits of `r7_calibration.run`."""
    panel, dt, maxiter, published = task
    started = perf_counter()
    prepared = _PreparedPanel(panel)
    option = fit(panel, "SV", compute_se=False)
    if published is not None:
        if not option.success or abs(option.loglik - published) > 0.05:
            raise ValueError(f"SV warm start {option.loglik:.4f} differs from the published {published:.4f}")
    elif not option.success or not np.isfinite(option.loglik):
        raise ValueError("The option-only SV warm start did not converge")
    svc, free = _joint_sv_pair(prepared, option, r7._series(option.variance, dt), dt, maxiter=maxiter)
    statistic = _lr(svc, free)
    if not np.isfinite(statistic):
        raise ValueError("The observed joint fits did not converge")
    svc_state = dict(params={k: float(v) for k, v in asdict(svc.params).items()}, physical=list(map(float, svc.physical_params)),
                     variance=svc.variance.tolist(), option_noise_sd=float(svc.option_noise_sd))
    return dict(statistic_r7=float(statistic), sv_option_loglik=float(option.loglik),
                svc_state=svc_state, seconds=perf_counter() - started,
                fits=[dict(model=value.model, option_loglik=float(value.option_loglik),
                           cir_loglik=float(value.cir_loglik), joint_loglik=float(value.loglik),
                           success=bool(value.success), iterations=int(value.niter),
                           alpha=float(value.physical_params[0]), beta=float(value.physical_params[1]),
                           sigma_v=float(value.physical_params[2]),
                           option_sigma_v=float(value.params.sigma_v)) for value in (svc, free)])


def _lock(directory):
    stream = (directory / ".r7_case.lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        stream.close()
        raise ValueError(f"R7 calibration is already running in {directory}") from error
    return stream


def run(config_path, cache, analysis_dir, out, cases, *, repetitions=199, workers=1, maxiter=550, max_nfev=150,
        limit=None, primary_dir=None):
    """Run every pending observed fit and draw of the requested cases in one pool."""
    if workers < 1 or repetitions < 1 or (limit is not None and limit < 0):
        raise ValueError("Invalid worker, repetition or limit count")
    started = perf_counter()
    config, selected, inputs, checked = load_cases(config_path, cache, analysis_dir, out, cases, repetitions=repetitions,
                                                   maxiter=maxiter, max_nfev=max_nfev, primary_dir=primary_dir)
    year_days = config["sample"]["year_basis_days"]
    seeds = np.random.SeedSequence(config["seed"]).spawn(repetitions)
    active = [case for case in selected if case.panel is not None]
    locks = []
    queue = []
    states = {}

    def schedule_draws(order, case):
        observed_path = case.directory / "observed.json"
        state = states[order]
        state["identity_sha256"] = sha256(observed_path)
        state["svc"] = r7._restore_svc(None, state["dt"], read_checked(observed_path)["svc_state"])
        draws = case.directory / "draws"
        pending = [index for index in range(repetitions) if not (draws / f"{index:03d}.json").exists()]
        if limit is not None:
            pending = pending[:limit]
        done = repetitions - sum(not (draws / f"{index:03d}.json").exists() for index in range(repetitions))
        print(f"{case.name}: {done} draws on disk, queueing {len(pending)}", flush=True)
        for index in pending:
            # Largest panels first: their draws dominate the tail of the pool.
            heapq.heappush(queue, (1, -case.n_cells, order, index))

    try:
        for order, case in enumerate(active):
            (case.directory / "draws").mkdir(parents=True, exist_ok=True)
            locks.append(_lock(case.directory))
            dt = np.diff(np.unique(case.panel.day)).astype(int) / year_days
            states[order] = dict(dt=dt)
            observed_path = case.directory / "observed.json"
            resume = observed_path.exists()
            if resume and read_checked(observed_path)["identity"] != case.identity:
                raise ValueError(f"{case.name}: existing checkpoints belong to another panel, source or design")
            _write_json(case.directory / "case.json", dict(
                method=case.method, support=case.support, n_trades=case.n_trades, n_wednesdays=case.n_wednesdays,
                n_cells=case.n_cells, panel_sha256=case.panel_sha256))
            if resume:
                schedule_draws(order, case)
            else:
                heapq.heappush(queue, (0, -case.n_cells, order, -1))
        failures = _execute(active, states, queue, seeds, workers, maxiter, max_nfev, schedule_draws)
    finally:
        for stream in locks:
            stream.close()
    for order, message in failures.items():
        active[order].error = message
    results = summarize(out, selected, repetitions)
    hashes = {_label(path): sha256(path) for path in sorted(inputs)} | dict(checked)
    write_manifest(out, results, [case.directory for case in selected], repetitions, config["seed"], hashes,
                   mode="run", workers=workers, seconds=perf_counter() - started,
                   threads=thread_environment())
    return results


def _execute(active, states, queue, seeds, workers, maxiter, max_nfev, schedule_draws):
    failures = {}
    total = sum(kind == 1 for kind, *_ in queue)
    finished = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        running = {}
        while queue or running:
            while queue and len(running) < workers:
                kind, _, order, index = heapq.heappop(queue)
                case, state = active[order], states[order]
                if kind == 0:
                    task = (case.panel, state["dt"], maxiter, case.published_sv_loglik)
                    running[executor.submit(_observe, task)] = (order, index)
                else:
                    task = (case.panel, state["dt"], state["svc"], seeds[index], maxiter, max_nfev)
                    running[executor.submit(r7._draw, task)] = (order, index)
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                order, index = running.pop(future)
                case = active[order]
                try:
                    result = future.result()
                except BrokenProcessPool:
                    raise  # a killed worker (e.g. out of memory): completed checkpoints stay, rerun to resume
                except Exception as error:  # noqa: BLE001 - recorded per case, other cases continue
                    label = "observed fit" if index < 0 else f"draw {index}"
                    failures[order] = f"{label}: {error!r}"
                    print(f"{case.name}: {label} failed: {error!r}", flush=True)
                    if index < 0:
                        _write_json(case.directory / "observed_error.json", dict(error=repr(error)))
                    continue
                if index < 0:
                    observed_path = case.directory / "observed.json"
                    write_checked(observed_path, dict(identity=case.identity) | result)
                    (case.directory / "observed_error.json").unlink(missing_ok=True)
                    print(f"{case.name}: observed R7 LR {result['statistic_r7']:.4f} ({result['seconds']:.0f} s)",
                          flush=True)
                    before = len(queue)
                    schedule_draws(order, case)
                    total += len(queue) - before
                else:
                    record = result | dict(draw=index, identity_sha256=states[order]["identity_sha256"])
                    write_checked(case.directory / "draws" / f"{index:03d}.json", record)
                    finished += 1
                    print(f"{case.name} draw {index}: LR {record['lr']} ({record['seconds']:.0f} s) "
                          f"[{finished}/{total}]", flush=True)
    return failures


def _write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def summarize(out, selected, repetitions):
    """Summarize each case with `r7_calibration.summarize` and tabulate all of them."""
    rows = []
    for case in selected:
        row = dict(method=case.method, support=case.support, directory=_label(case.directory),
                   n_trades=case.n_trades, n_wednesdays=case.n_wednesdays, n_cells=case.n_cells,
                   panel_sha256=case.panel_sha256, status=case.status)
        observed_path = case.directory / "observed.json"
        if case.status == "insufficient_sample" or not observed_path.exists():
            error_path = case.directory / "observed_error.json"
            if case.status != "insufficient_sample":
                row["status"] = "observed_fit_failed" if error_path.exists() else "not_started"
            row["error"] = case.error or (json.loads(error_path.read_text())["error"] if error_path.exists() else None)
            rows.append(row)
            continue
        result = r7.summarize(case.directory, repetitions)
        identity = result["identity"]
        row.update(status=result["status"], panel_sha256=identity["panel_sha256"],
                   statistic_r7=result["statistic_r7"], observed_sha256=result["observed_sha256"],
                   completed_draws=result.get("completed_draws", repetitions), repetitions=repetitions,
                   successful_draws=result.get("successful_draws"), exceedances=result.get("exceedances"),
                   p_bootstrap=result.get("p_bootstrap"), p_chi2_2_diagnostic=result.get("p_chi2_2_diagnostic"),
                   mc_low=(result.get("mc_interval") or [None, None])[0],
                   mc_high=(result.get("mc_interval") or [None, None])[1],
                   null_lr_q95=(result.get("null_lr_quantiles") or {}).get("q95"), error=case.error)
        if identity.get("n_trades") is not None:
            row.update(n_trades=identity["n_trades"], n_wednesdays=identity["n_wednesdays"])
        rows.append(row)
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / (SUMMARY_TABLE + ".partial")
    table.to_csv(temporary, index=False)
    temporary.replace(out / SUMMARY_TABLE)
    return rows


def _label(path):
    path = Path(path)
    for root in (r7.ROOT, r7.ROOT.resolve()):
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    return str(path)


def thread_environment():
    """The BLAS and OpenMP thread limits this process and its pool workers run with (None: unset)."""
    return {variable: os.environ.get(variable) for variable in THREAD_VARIABLES}


def write_manifest(out, rows, directories, repetitions, seed, input_hashes, *, mode, workers=None, seconds=None,
                   threads=None):
    """Hashes of the verified inputs and of every published output file."""
    outputs = {SUMMARY_TABLE: out / SUMMARY_TABLE}
    for directory in directories:
        for path in sorted([directory / "case.json", directory / "observed.json", directory / "r7_summary.json",
                            *directory.glob("draws/*.json")]):
            if path.exists():
                outputs[path.relative_to(out).as_posix() if path.is_relative_to(out) else _label(path)] = path
    record = dict(scope="R7 joint SVC restriction bootstrap on the registered forward cases", mode=mode,
                  repetitions=repetitions, seed=seed, workers=workers, seconds=seconds,
                  thread_environment=threads,
                  cases=[{key: row.get(key) for key in ("method", "support", "directory", "status", "n_trades",
                                                         "n_wednesdays", "panel_sha256", "observed_sha256")}
                         for row in rows],
                  input_sha256=input_hashes, output_sha256={key: sha256(path) for key, path in outputs.items()})
    _write_json(out / "manifest.json", record)
    return record


def summarize_only(out, cases, repetitions, primary_dir=None):
    """Re-summarize existing case directories; keep the inputs and threads of the last run manifest."""
    selected = []
    for method, support in cases:
        directory = primary_dir if (method, support) == PRIMARY_CASE and primary_dir else out / case_name(method, support)
        shape = json.loads((directory / "case.json").read_text()) if (directory / "case.json").exists() else {}
        selected.append(Case(method, support, directory, None, shape.get("n_trades"), shape.get("n_wednesdays"),
                             shape.get("n_cells"), shape.get("panel_sha256"), None))
    rows = summarize(out, selected, repetitions)
    previous = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    record = write_manifest(out, rows, [case.directory for case in selected], repetitions, previous.get("seed"),
                            previous.get("input_sha256", {}), mode="summarize_only",
                            workers=previous.get("workers"), threads=previous.get("thread_environment"))
    return rows, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--analysis-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True, help="one subdirectory <method>__<support> per case")
    methods = [*fs.METHODS, *ALIASES, "all"]
    parser.add_argument("--forward-method", nargs="+", choices=methods, default=[fs.PRIMARY],
                        help="registered forward definitions (default: primary index times basis)")
    parser.add_argument("--support", nargs="+", choices=[*fs.SUPPORTS, "all"], default=["method_specific"])
    parser.add_argument("--case", action="append", choices=[":".join(case) for case in fs.CASES],
                        help="explicit method:support, one flag per case (replaces --forward-method/--support)")
    parser.add_argument("--primary-dir", type=Path,
                        help="directory of the primary method-specific case, e.g. an r7_calibration output")
    parser.add_argument("--repetitions", type=int, default=199, help="joint_fit's registered default")
    parser.add_argument("--workers", type=int, default=1, help="one shared process pool for all requested cases")
    parser.add_argument("--limit", type=int, help="run at most this many pending draws per case (timing probe)")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    if args.case:
        cases = [case for case in fs.CASES if ":".join(case) in args.case]
    else:
        cases = select_cases(args.forward_method, args.support)
    out = args.out_dir.resolve()
    primary_dir = args.primary_dir.resolve() if args.primary_dir else None
    if args.summarize_only:
        rows, _ = summarize_only(out, cases, args.repetitions, primary_dir)
        return 0 if all(row["status"] == "ok" for row in rows) else 1
    if args.config is None or args.cache is None or args.analysis_dir is None:
        parser.error("--config, --cache and --analysis-dir are required unless --summarize-only")
    rows = run(args.config.resolve(), args.cache.resolve(), args.analysis_dir.resolve(), out, cases,
               repetitions=args.repetitions, workers=args.workers, limit=args.limit, primary_dir=primary_dir)
    for row in rows:
        print(f"{row['method']}:{row['support']} {row['status']} p={row.get('p_bootstrap')} "
              f"({row.get('completed_draws')}/{args.repetitions} draws)", flush=True)
    failed = [row for row in rows if row["status"] != "insufficient_sample"
              and (row["status"] == "observed_fit_failed" or row.get("error"))]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
