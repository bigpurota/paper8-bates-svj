"""Point estimates R3–R6 for registered robustness specifications on the two-year design.

Each specification changes the currency or the time window of the published
two-year control (BTC, 14:00–17:00 UTC) and keeps the primary window-median
forward:

  btc_robustness_window  BTC, robustness window 08:00–11:00 UTC
  eth_primary_window     ETH, primary window 14:00–17:00 UTC
  eth_robustness_window  ETH, robustness window 08:00–11:00 UTC
  btc_primary_window     BTC, primary window (opt-in control: rebuilds the published panel)

The moneyness scale of each currency is calibrated on that currency's own
primary window and primary forward (``sample.moneyness.sigma_atm_calibration``,
``by_currency``), so a robustness window reuses its currency's primary scale.

The estimator is ``forward_sensitivity._evaluate`` with the CPU ``fit`` and
``fit_cir``, exactly as in ``forward_points``. The joint tests R7–R9 are not
computed. The units of work are the option fits ``fit(panel, model,
compute_se=False)`` per (specification, model), run in parallel and stored as
one checked JSON file each. The R3–R6 rows of a specification are then
checkpointed as one case file. A rerun resumes from the stored fits and cases.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import yaml

from . import forward_sensitivity as fs
from .analysis_panel import load_analysis_panel
from .analysis_tables import ACTIVE
from .estimate import FitResult, OptionPanel
from .fit_progress import json_digest, read_checked, write_checked
from .pricing import BatesParams
from .run_analysis import ROOT, option_panel, sha256, verify_archive, verify_forward_audit, verify_preregistration


SPECS = {
    "btc_robustness_window": ("BTC", "robustness"),
    "eth_primary_window": ("ETH", "primary"),
    "eth_robustness_window": ("ETH", "robustness"),
    "btc_primary_window": ("BTC", "primary"),
}
DEFAULT_SPECS = ("btc_robustness_window", "eth_primary_window", "eth_robustness_window")
CONTROL = "btc_primary_window"
DEFAULT_OUT = Path("results/cuda-btc-comparison-20261204/spec_points")
METRICS = ("R3", "R4", "R5", "R6")
# A stored fit depends on the panel and on these sources only.
FIT_SOURCES = ("estimate.py", "pricing.py")
CASE_SOURCES = (*FIT_SOURCES, "analysis_tables.py", "forward_sensitivity.py", "run_analysis.py",
                "spec_points.py", "vol_timeseries.py")
# Estimator sources that the published analysis also hashed.
ESTIMATOR_SOURCES = ("analysis_panel.py", "analysis_tables.py", "estimate.py", "pricing.py", "run_analysis.py",
                     "vol_timeseries.py")
FIT_CALL = "forward_sensitivity.fit(option_panel(frame), model, compute_se=False)"
NATIVE_CHECK = "native_exact"


def _relative(path):
    path = Path(path).absolute()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def _imported_sources():
    """Every project module loaded by this run, for the manifest."""
    return {Path(module.__file__) for name, module in list(sys.modules.items())
            if name.startswith(f"{__package__}.") and getattr(module, "__file__", None)}


def _sources(names):
    return {name: sha256(ROOT / "src" / name) for name in names}


def fitted_models(frame, models):
    """Models that `_evaluate` fits; it marks the others as insufficient samples."""
    n_days = frame["date"].nunique()
    return [model for model in models if n_days >= 2 and len(frame) - n_days > len(ACTIVE[model])]


def encode_fit(result):
    """Fields of a FitResult that `_evaluate` and `option_row` read, losslessly as JSON."""
    def finite(value):
        return float(value) if value is not None and np.isfinite(value) else None

    return dict(model=result.model, params={key: float(value) for key, value in asdict(result.params).items()},
                days=[str(day) for day in np.asarray(result.days, dtype="datetime64[D]")],
                variance=[float(value) for value in result.variance], se={key: finite(value) for key, value in result.se.items()},
                sse=finite(result.sse), loglik=finite(result.loglik), success=bool(result.success),
                message=str(result.message), nfev=int(result.nfev), at_bounds=list(result.at_bounds))


def decode_fit(record):
    """Fitted prices, residuals and covariances are not stored; R3–R6 never read them."""
    def number(value):
        return np.nan if value is None else value

    return FitResult(record["model"], BatesParams(**record["params"]), np.array(record["days"], dtype="datetime64[D]"),
                     np.array(record["variance"], dtype=float), None, None,
                     {key: number(value) for key, value in record["se"].items()}, None, number(record["sse"]),
                     number(record["loglik"]), record["success"], record["message"], record["nfev"],
                     tuple(record["at_bounds"]))


def fit_unit(task):
    """One unit of work: the option fit `_evaluate` would run for this model."""
    spec, model, panel = task
    started = perf_counter()
    result = fs.fit(panel, model, compute_se=False)
    return spec, model, encode_fit(result), perf_counter() - started


def _stored(path, key):
    if not path.is_file():
        return None
    try:
        record = read_checked(path)
    except (OSError, KeyError, ValueError):
        return None
    return record if record.get("key") == key else None


def evaluate_case(frame, config, fits):
    """Run `forward_sensitivity._evaluate` on stored fits of exactly this panel."""
    expected = option_panel(frame, OptionPanel)

    def estimate(panel, model, *, compute_se):
        if compute_se or model not in fits:
            raise KeyError(f"No stored fit for {model}")
        if any(not np.array_equal(getattr(panel, name), getattr(expected, name))
               for name in ("day", "maturity", "strike_over_forward", "rate", "is_call", "premium_over_forward")):
            raise ValueError("The stored fits belong to another panel")
        return decode_fit(fits[model])

    model_rows, metrics, _ = fs._evaluate(frame, config, estimate=estimate, estimate_cir=fs.fit_cir, fit_joint=None,
                                          size_recovery_passed=False, fit_jump_presence=None)
    return model_rows, [row for row in metrics if row["id"] in METRICS]


def _bind_to_analysis(analysis_dir, config_path, cache):
    """Inputs must be those of the published two-year analysis; report estimator source drift."""
    manifest_path = analysis_dir / "analysis_manifest.json"
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))["input_sha256"]
    checked = {manifest_path}
    if recorded.get("config.yaml") != sha256(config_path):
        raise ValueError("The configuration differs from the published analysis")
    for name in ("deribit_trades.parquet", "fred.parquet", "deribit_coverage.json", "fred_coverage.json"):
        key = f"data/cache/{name}"
        if recorded.get(key) != sha256(cache / name):
            raise ValueError(f"{cache / name} differs from the input of {analysis_dir.name}")
        checked.add(cache / name)
    audit = analysis_dir / "forward_audit" / "manifest.json"
    if recorded.get(f"results/{analysis_dir.name}/forward_audit/manifest.json") != sha256(audit):
        raise ValueError("The forward audit differs from the one used by the published analysis")
    drift = {name: recorded.get(f"src/{name}") == sha256(ROOT / "src" / name) for name in ESTIMATOR_SOURCES}
    return checked | {audit}, drift


def _published_reference(analysis_dir):
    calibration = pd.read_csv(analysis_dir / "panel_calibration.csv").set_index("currency")
    table2 = pd.read_csv(analysis_dir / "table2.csv").set_index("model")
    return calibration, table2, {analysis_dir / "panel_calibration.csv", analysis_dir / "table2.csv"}


def _native_status(analysis_dir, config, currency, window):
    """Status of the native exact-forward check for this currency and window in the forward audit."""
    amendment = yaml.safe_load((ROOT / fs.AMENDMENT).read_text(encoding="utf-8"))
    checks = pd.read_csv(analysis_dir / "forward_audit" / "checks.csv")
    label = "-".join(clock.split(":")[0] for clock in config["sample"][f"{window}_window"])
    rows = checks.loc[checks["currency"].eq(currency) & checks["window"].eq(label) & checks["check"].eq(NATIVE_CHECK)
                      & checks["convention"].eq(amendment["primary_convention"])]
    return dict(native_exact_status=rows["status"].item() if len(rows) == 1 else None,
                native_exact_matches=int(rows["matches"].item()) if len(rows) == 1 else None,
                native_exact_total=int(rows["total"].item()) if len(rows) == 1 else None)


def build_spec(cache, config_path, config, spec):
    currency, window = SPECS[spec]
    forward = config["sample"]["forward"]["primary"]
    result = load_analysis_panel(cache, config_path, currency=currency, window=window, forward_method=forward)
    frame = result.panel
    if frame.empty:
        raise ValueError(f"{spec}: the panel contains no eligible trades")
    fs._trade_ids(frame)
    dates = frame["date"]
    summary = dict(spec=spec, currency=currency, window=window, forward=forward, trades=len(frame),
                   wednesdays=int(dates.nunique()), scheduled_wednesdays=len(result.coverage),
                   first_date=str(dates.min().date()), last_date=str(dates.max().date()),
                   options_in_window=int(result.coverage["n_options_in_window"].sum()),
                   sigma_atm=result.sigma_atm, sigma_atm_calibration_trades=result.calibration_n,
                   panel_sha256=fs._case_digest(frame))
    audit = result.audit.assign(spec=spec, currency=currency, window=window)
    return frame, summary, audit


def _check_design(config):
    sample = config["sample"]
    moneyness = sample["moneyness"]
    calibration = moneyness["sigma_atm_calibration"]
    if moneyness["sigma_atm"] is not None or calibration.get("by_currency") is not True:
        raise ValueError("Specifications require a per-currency ATM scale calibrated from the data")
    if (sample["primary_currency"], sample["robustness_currency"]) != ("BTC", "ETH"):
        raise ValueError("The registered currencies must be BTC (primary) and ETH (robustness)")
    if list(config["estimation"]["models"]) != ["BS", "DV", "DVJD", "SV", "SVJD"]:
        raise ValueError("Specifications require the five registered option models")


def _check_reference(summary, calibration, table2):
    """BTC panels must use the published BTC scale; the control must rebuild the published panel."""
    currency = summary["currency"]
    if currency in calibration.index:
        published = calibration.loc[currency]
        if (not np.isclose(summary["sigma_atm"], published["sigma_atm"], rtol=0, atol=1e-12)
                or summary["sigma_atm_calibration_trades"] != int(published["n_calibration_trades"])):
            raise ValueError(f"{summary['spec']}: ATM scale differs from the published {currency} calibration")
    if summary["spec"] == CONTROL and (summary["trades"], summary["wednesdays"]) != (
            int(table2.loc["SV", "n_trades"]), int(table2.loc["SV", "n_wednesdays"])):
        raise ValueError("The control panel differs in size from the published Table 2")


def _run_units(tasks, jobs, on_result):
    """Run fits longest first; persist each as it finishes and report failures at the end."""
    failures = []
    if jobs == 1:
        for task in tasks:
            try:
                on_result(*fit_unit(task))
            except (ArithmeticError, ValueError) as error:
                failures.append(f"{task[0]}:{task[1]}: {error!r}")
        return failures
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(fit_unit, task): task[:2] for task in tasks}
        for future in as_completed(futures):
            try:
                on_result(*future.result())
            except (ArithmeticError, ValueError) as error:
                failures.append("{}:{}: {!r}".format(*futures[future], error))
    return failures


def run(config_path, cache, analysis_dir, out, *, specs=DEFAULT_SPECS, jobs=1, panels_only=False):
    started = perf_counter()
    stages = {}
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _check_design(config)
    inputs = verify_preregistration(config_path, ROOT)
    inputs |= verify_archive(cache, config["sample"])
    inputs |= verify_forward_audit(analysis_dir / "forward_audit", cache, ROOT, config_path)
    bound, source_match = _bind_to_analysis(analysis_dir, config_path, cache)
    calibration, table2, reference_files = _published_reference(analysis_dir)
    inputs |= bound | reference_files | {ROOT / fs.AMENDMENT, analysis_dir / "forward_audit" / "checks.csv"}
    inputs |= {ROOT / "src" / name for name in CASE_SOURCES} | _imported_sources()
    input_hashes = {path: sha256(path) for path in inputs}
    stages["verify"] = perf_counter() - started

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Specification points are already running in {out}") from error
        tick = perf_counter()
        frames, summaries, audits = {}, [], []
        for spec in specs:
            frame, summary, audit = build_spec(cache, config_path, config, spec)
            _check_reference(summary, calibration, table2)
            summary |= _native_status(analysis_dir, config, summary["currency"], summary["window"])
            frames[spec] = frame
            summaries.append(summary)
            audits.append(audit)
            print(json.dumps({key: summary[key] for key in (
                "spec", "trades", "wednesdays", "scheduled_wednesdays", "sigma_atm", "sigma_atm_calibration_trades")}),
                flush=True)
        stages["panels"] = perf_counter() - tick
        tables = {"panels.csv": pd.DataFrame(summaries), "panel_audit.csv": pd.concat(audits, ignore_index=True)}
        if any(sha256(path) != digest for path, digest in input_hashes.items()):
            raise ValueError("Inputs changed during panel construction")
        record = dict(scope="point estimates R3–R6 for registered robustness specifications",
                      design="two-year control", analysis_run_id=analysis_dir.name, specs=list(specs),
                      estimator=dict(evaluate="forward_sensitivity._evaluate", fit=FIT_CALL,
                                     cir="forward_sensitivity.fit_cir via run_analysis.try_cir, compute_se=False",
                                     joint_tests="not computed"),
                      published_analysis_estimator_sources_match=source_match, jobs=jobs,
                      environment=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                                       scipy=scipy.__version__),
                      input_sha256={_relative(path): digest for path, digest in sorted(input_hashes.items(), key=str)},
                      panels={summary["spec"]: summary for summary in summaries})
        if not panels_only:
            tables |= _estimate(frames, summaries, config, config_path, out / ".checkpoints", jobs, record)
        stages["estimates"] = perf_counter() - tick - stages["panels"]
        if any(sha256(path) != digest for path, digest in input_hashes.items()):
            raise ValueError("Inputs changed during estimation")
        record |= dict(status="panels_only" if panels_only else "complete", elapsed_seconds_by_stage=stages,
                       completed_at_utc=datetime.now(timezone.utc).isoformat())
        with TemporaryDirectory(prefix=".spec-points-", dir=out) as stage_dir:
            stage = Path(stage_dir)
            for name, table in tables.items():
                table.to_csv(stage / name, index=False)
            record["output_sha256"] = {name: sha256(stage / name) for name in tables}
            (stage / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
                                                 encoding="utf-8")
            for name in (*tables, "manifest.json"):
                (stage / name).replace(out / name)
    return tables


def _estimate(frames, summaries, config, config_path, directory, jobs, record):
    models = config["estimation"]["models"]
    config_digest = sha256(config_path)
    fit_sources, case_sources = _sources(FIT_SOURCES), _sources(CASE_SOURCES)
    identities = {summary["spec"]: {key: summary[key] for key in ("spec", "currency", "window", "forward")}
                  for summary in summaries}
    digests = {summary["spec"]: summary["panel_sha256"] for summary in summaries}
    pending, fits, case_keys, cases = [], {}, {}, {}
    for spec, frame in frames.items():
        (directory / spec).mkdir(parents=True, exist_ok=True)
        base = identities[spec] | dict(panel_sha256=digests[spec], config_sha256=config_digest)
        case_keys[spec] = base | dict(source_sha256=case_sources)
        stored = _stored(directory / spec / "case.json", case_keys[spec])
        if stored is not None:
            cases[spec] = stored
            continue
        fits[spec] = {}
        for model in fitted_models(frame, models):
            key = base | dict(model=model, call=FIT_CALL, source_sha256=fit_sources)
            stored = _stored(directory / spec / f"{model}.json", key)
            if stored is not None:
                fits[spec][model] = stored
            else:
                pending.append((len(ACTIVE[model]), len(frame), spec, model, key))
    pending.sort(reverse=True)
    panels = {spec: option_panel(frames[spec], OptionPanel) for spec in {task[2] for task in pending}}
    keys = {(spec, model): key for *_, spec, model, key in pending}
    print(f"{sum(map(len, fits.values()))} fits and {len(cases)} cases on disk; running {len(pending)} fits "
          f"with {jobs} workers", flush=True)

    def store(spec, model, result, seconds):
        stored = dict(key=keys[spec, model], fit=result, seconds=seconds)
        write_checked(directory / spec / f"{model}.json", stored)
        fits[spec][model] = read_checked(directory / spec / f"{model}.json")
        print(f"{spec} {model}: lnL {result['loglik']} success {result['success']} ({seconds:.0f} s)", flush=True)

    failures = _run_units([(spec, model, panels[spec]) for *_, spec, model, _ in pending], jobs, store)
    if failures:
        raise ValueError("Fits failed (finished fits are stored): " + "; ".join(failures))
    for spec, stored in fits.items():
        model_rows, metrics = evaluate_case(frames[spec], config, {model: item["fit"] for model, item in stored.items()})
        case = dict(key=case_keys[spec], fit_sha256={model: json_digest(item) for model, item in stored.items()},
                    fit_seconds={model: item["seconds"] for model, item in stored.items()},
                    model_rows=model_rows, metrics=metrics)
        write_checked(directory / spec / "case.json", case)
        cases[spec] = read_checked(directory / spec / "case.json")
    model_rows, metrics = [], []
    for summary in summaries:
        spec = summary["spec"]
        identity = identities[spec] | dict(trades=summary["trades"], wednesdays=summary["wednesdays"])
        model_rows.extend(identity | row for row in cases[spec]["model_rows"])
        metrics.extend(identity | row for row in cases[spec]["metrics"])
    record["cases"] = {spec: dict(case_sha256=json_digest(case), fit_sha256=case["fit_sha256"],
                                  fit_seconds=case["fit_seconds"]) for spec, case in cases.items()}
    return {"r3_r6.csv": pd.DataFrame(metrics), "model_fits.csv": pd.DataFrame(model_rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--analysis-dir", type=Path, default=Path("results/cuda-btc-comparison-20261204"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=1, help="parallel option fits, one per (specification, model)")
    parser.add_argument("--spec", action="append", choices=list(SPECS),
                        help=f"specification to run, one flag each (default: {', '.join(DEFAULT_SPECS)})")
    parser.add_argument("--panels-only", action="store_true", help="build and count the panels without fitting")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    specs = tuple(dict.fromkeys(args.spec)) if args.spec else DEFAULT_SPECS
    try:
        run(args.config.absolute(), args.cache.absolute(), args.analysis_dir.absolute(), args.out_dir.absolute(),
            specs=specs, jobs=args.jobs, panels_only=args.panels_only)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Specification points: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
