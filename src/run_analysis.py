"""Run the preregistered primary option analysis and write Tables 2–5.

The market CLI checks the preregistration and the WP0/WP1/WP2 results.
The synthetic tests use a small in-memory panel.
"""

import argparse
import fcntl
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from itertools import batched
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.stats import chi2
import yaml

from .analysis_tables import (
    ACTIVE, CIR_PARAMETERS, cir_rows, figure3, format_number, option_row,
    paper_comparison, read_figure3, residual_cells, return_comparison, variance_intervals,
)
from .fit_progress import fit_row, json_digest, read_checked, write_checked, write_fit_progress
from .historical_design import (
    AVAILABILITY_FILE, COMPARISON_CONFIG, COVERAGE_FILE, FIELDS_BY_YEAR_FILE, HISTORICAL_CONFIG, HISTORICAL_READY,
    KNOWN_SIMULATION_DESIGN, archive_coverage, check_historical_snapshot, expected_windows, historical, market_cache,
    require_separate_result,
)


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path("src/paper_numbers.yaml")
DIGITIZED = Path("data/paper_digitized/figure3.csv")
FORWARD_AMENDMENT = Path("docs/preregistration/forward_amendment.yaml")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_preregistration(config, root):
    folder = root / "docs/preregistration"
    tracked = {root / FORWARD_AMENDMENT, folder / "native_evidence.yaml"}
    runtime_digest = sha256(config)
    for stem in ("config", "config_pre_btc"):
        frozen = folder / f"{stem}.yaml"
        checksum = folder / f"{stem}.sha256"
        expected = checksum.read_text(encoding="utf-8").split()[0]
        if sha256(frozen) != expected:
            raise ValueError("Market fit blocked because the config differs from the frozen preregistration")
        tracked.update((frozen, checksum))
    runtime_path = Path("config.yaml")
    if runtime_digest != expected:
        runtime_path = HISTORICAL_CONFIG
        frozen = root / runtime_path
        checksum = frozen.with_suffix(".sha256")
        if (not frozen.is_file() or not checksum.is_file() or sha256(frozen) != runtime_digest
                or checksum.read_text(encoding="utf-8").split()[:1] != [runtime_digest]):
            raise ValueError("Market fit blocked because the config differs from the frozen preregistration")
        new, base = (yaml.safe_load(path.read_text(encoding="utf-8")) for path in (frozen, root / COMPARISON_CONFIG))
        check_historical_snapshot(new, base)
        tracked.update((frozen, checksum))
    # A release ZIP carries both immutable snapshots and their checksums.
    if (root / ".git").exists():
        check_paths = [(path, path.relative_to(root)) for path in tracked] + [(config, runtime_path)]
        for path, relative in check_paths:
            revision = subprocess.run(["git", "-C", root, "show", f"HEAD:{relative}"],
                                      capture_output=True, check=False)
            if revision.returncode or hashlib.sha256(revision.stdout).hexdigest() != sha256(path):
                raise ValueError(f"Market fit blocked because {relative} is absent or different in HEAD")
    return tracked | {config}


def historical_archive(cache, sample, config_path, archive_bytes=None):
    deribit_path = cache / "deribit_coverage.json"
    if archive_bytes is None:
        archive_bytes = deribit_path.read_bytes()
    availability_path = cache / AVAILABILITY_FILE
    availability = json.loads(availability_path.read_text(encoding="utf-8")) if availability_path.exists() else None
    source_files = {availability_path} if availability is not None else set()
    report = archive_coverage(sample, json.loads(archive_bytes), availability,
                              config_sha256=sha256(config_path), deribit_coverage_sha256=hashlib.sha256(archive_bytes).hexdigest())
    return *report, source_files


def verify_archive(cache, sample, historical_config_path=None):
    deribit_path = cache / "deribit_coverage.json"
    archive_bytes = deribit_path.read_bytes()
    deribit = json.loads(archive_bytes)
    extra_inputs = set()
    if historical_config_path is not None:
        status, counts, _, extra_inputs = historical_archive(cache, sample, historical_config_path, archive_bytes)
        if status not in HISTORICAL_READY:
            raise ValueError("Historical archive has unresolved coverage "
                             f"({counts['unverified_windows']} unverified windows; "
                             f"{counts['archived_windows']}/{counts['expected_windows']} archived)")
    elif deribit.get("complete") is not True:
        windows = deribit["trades"]
        raise ValueError("WP0 archive incomplete "
                         f"({windows['archived_windows']}/{windows['expected_windows']} archived windows)")
    if historical_config_path is None:
        archived = {(row["date"], row["currency"], row["kind"], row["window"])
                    for row in deribit["trades"]["windows"] if row["archived"] is True}
        missing = expected_windows(sample) - archived
        if missing:
            raise ValueError(f"WP0 archive is missing {len(missing)} preregistered trade windows")
    fred_path = cache / "fred_coverage.json"
    fred = json.loads(fred_path.read_text(encoding="utf-8"))
    if fred.get("complete") is not True:
        raise ValueError("WP0 FRED archive incomplete")
    files = {"deribit_trades.parquet": deribit["trades"]["sha256"],
             "deribit_dvol.parquet": deribit["dvol"]["sha256"],
             "fred.parquet": fred["cache_sha256"]}
    for name, digest in files.items():
        if sha256(cache / name) != digest:
            raise ValueError(f"WP0 cache differs from audited archive: {name}")
    return {deribit_path, fred_path, *(cache / name for name in files)} | extra_inputs


def original_iv_summary(arbitration, sample):
    """Keep the original all-trade denominator for the primary BTC design."""
    population = f"{sample['primary_currency']}_primary_design"
    rows = arbitration.loc[arbitration["population"].eq(population)].dropna(subset=["match_fraction"])
    if rows.empty:
        return {"match_fraction": None}
    best = rows.loc[rows["match_fraction"].idxmax()]
    return {"match_fraction": float(best["match_fraction"]), "matches": int(best["matches"]),
            "venue_iv_available": int(best["venue_iv_available"]), "total_trades": int(best["total_trades"]),
            "match_fraction_all_trades": float(best["matches"] / best["total_trades"]), "forward": best["forward"],
            "convention": best["convention"],
            "original_cutoff": sample["iv_audit"]["min_matching_fraction_inclusive"]}


def verify_forward_audit(directory, cache, root, config_path=None):
    """Require convention confirmation under the committed forward amendment."""
    amendment = root / FORWARD_AMENDMENT
    manifest_path = directory / "manifest.json"
    outputs = [directory / name for name in ("checks.csv", "data_audit.csv")]
    if not manifest_path.is_file() or any(not path.is_file() for path in outputs):
        raise ValueError(f"WP0 convention confirmation unavailable at {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config_path = config_path or root / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sample = config["sample"]
    input_paths = {amendment.name: amendment, "config.yaml": config_path}
    if historical(config):
        status, counts, _, evidence = historical_archive(cache, sample, config_path)
        if status not in HISTORICAL_READY or manifest.get("run_status") != status or manifest.get("archive_coverage") != counts:
            raise ValueError("WP0 historical convention confirmation requires matching documented archive coverage")
        input_paths.update({path.name: path for path in evidence})
        outputs.extend(directory / name for name in (COVERAGE_FILE, FIELDS_BY_YEAR_FILE))
    elif manifest.get("run_status") != "complete":
        raise ValueError("WP0 convention confirmation requires a full-archive run")
    for name in ("deribit_trades.parquet", "deribit_coverage.json", "fred.parquet", "fred_coverage.json"):
        input_paths[name] = cache / name
    audit_code = {name: root / "src" / name for name in ("forward_audit.py", "panel.py")}
    if historical(config):
        audit_code["historical_design.py"] = root / "src/historical_design.py"
    for name, path in audit_code.items():
        if manifest.get("code_sha256", {}).get(name) != sha256(path):
            raise ValueError(f"WP0 convention confirmation uses a different {name}")
    recorded = manifest["input_sha256"]
    for name, digest in recorded.items():
        if digest and name.startswith("deribit_native_") and Path(name).name == name:
            input_paths[name] = cache / name
    native_design = amendment.with_name("native_evidence.yaml")
    if native_design.is_file():
        input_paths[native_design.name] = native_design
    for name, path in input_paths.items():
        if recorded.get(name) != sha256(path):
            raise ValueError(f"WP0 convention confirmation uses a different {name}")
    for path in outputs:
        if manifest["output_sha256"].get(path.name) != sha256(path):
            raise ValueError(f"WP0 convention confirmation output changed: {path.name}")
    design = yaml.safe_load(amendment.read_text(encoding="utf-8"))
    window = "-".join(clock.split(":")[0] for clock in sample["primary_window"])
    decisions = pd.read_csv(outputs[0])
    decisions = decisions.loc[decisions["currency"].eq(sample["primary_currency"])
                              & decisions["window"].eq(window)
                              & decisions["convention"].eq(design["primary_convention"])].set_index("check")
    required = {"crossfit", "call_put", "synchronous_mark", "native_exact"}
    if not decisions.index.is_unique or not required.issubset(decisions.index):
        raise ValueError("WP0 convention confirmation is incomplete or ambiguous for BTC")
    statuses = decisions.loc[sorted(required), "status"].to_dict()
    if manifest["checks"] != statuses:
        raise ValueError("WP0 convention confirmation statuses disagree with the manifest")
    basis = manifest["decision_basis"]
    if basis == "native_exact":
        confirmed = statuses["native_exact"] == "pass"
    elif basis == "preregistered_proxies":
        confirmed = statuses["native_exact"] == "inconclusive" and all(
            statuses[name] == "pass" for name in required - {"native_exact"})
    else:
        raise ValueError(f"Unknown WP0 convention confirmation basis: {basis}")
    if manifest["decision"] != "supported" or not confirmed:
        detail = ", ".join(f"{name}={value}" for name, value in statuses.items())
        raise ValueError(f"WP0 convention confirmation {manifest['decision']} ({detail})")
    return {manifest_path, *input_paths.values(), *audit_code.values(), *outputs}


def verify_simulations(directory, config, config_path, root):
    paths = {name: directory / name for name in ("run_manifest.json", "panel_summary.csv", "panel_checks.csv")}
    manifest_path = paths["run_manifest.json"]
    if not manifest_path.is_file():
        raise ValueError(f"WP2 simulation results unavailable at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if historical(config):
        config_path = root / COMPARISON_CONFIG
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if manifest.get("config_sha256") != sha256(config_path):
        original = root / "docs/preregistration/config.yaml"
        if (manifest.get("config_sha256") != sha256(original)
                or yaml.safe_load(original.read_text()) != {k:v for k,v in config.items() if k != "reporting"}):
            raise ValueError("WP2 results do not use the preregistered simulation design")
    code = manifest["code_sha256"]
    for name in ("estimate.py", "pricing.py", "simulate.py", "vol_timeseries.py"):
        if code.get(f"src/{name}") != sha256(root / "src" / name):
            raise ValueError(f"WP2 results use a different src/{name}")
    summary = pd.read_csv(paths["panel_summary.csv"]).set_index("world")
    worlds = ["J", "SV", "BS"]
    if not summary.index.is_unique or not set(worlds).issubset(summary.index) or not summary.loc[worlds, "repetitions"].ge(
            config["simulation"]["panel_repetitions"]).all():
        raise ValueError("WP2 does not contain all preregistered J/SV/BS replications")
    if not paths["panel_checks.csv"].is_file():
        raise ValueError("WP2 criterion results unavailable; J/SV/BS must pass before fitting")
    checks = pd.read_csv(paths["panel_checks.csv"])
    if not set(worlds).issubset(checks["world"]):
        raise ValueError("WP2 criterion results do not cover every prerequisite world")
    failed = checks.loc[~checks["passed"].eq(True)]
    failed = (failed["world"] + "/" + failed["check"]).tolist()
    diagnostics = set()
    if config.get("reporting", {}).get("simulation_size_check", {}).get("null_free_share_diagnostic_is_blocking") is False:
        diagnostics = {"SV/sqrt_jump_variance", "BS/sqrt_jump_variance"}
    blocking = sorted(set(failed) - diagnostics)
    if blocking:
        raise ValueError(f"WP2 criteria failed: {', '.join(blocking)}")
    if manifest.get("panel_checks_passed") != (not failed):
        raise ValueError("WP2 manifest disagrees with reported simulation checks")
    return set(paths.values()), summary


def option_panel(frame, factory):
    if frame.empty:
        raise ValueError("The analytical panel contains no eligible trades")
    ticks = frame["normalized_tick"].to_numpy(dtype=float)
    bins = frame["moneyness_bin"].to_numpy()
    if not np.all(np.isfinite(ticks) & (ticks > 0)) or not np.all(np.isin(bins, np.arange(10))):
        raise ValueError("The analytical panel needs positive normalized ticks and bin IDs from 0 to 9")
    dates = pd.to_datetime(frame["date"], utc=True)
    if not dates.dt.day_of_week.eq(2).all():
        raise ValueError("The preregistered panel must consist of Wednesdays")
    columns = ("maturity", "strike_over_forward", "rate", "is_call", "premium_over_forward")
    return factory(dates.to_numpy(dtype="datetime64[D]"), *(frame[col].to_numpy() for col in columns))


def try_cir(fit_cir, dates, variances, year_days, *, compute_se=True, valid_transitions=None):
    values = np.asarray(variances)
    if (len(values) < 5 or not np.all(np.isfinite(values) & (values > 0))
            or np.ptp(values) <= 1e-12 * np.max(values)):
        return None
    if valid_transitions is not None and np.count_nonzero(valid_transitions) < 4:
        return None
    result = fit_cir(values, variance_intervals(dates, year_days), compute_se=compute_se,
                     valid_transitions=valid_transitions)
    params = [getattr(result, name) for name in CIR_PARAMETERS]
    if result.success and np.isfinite(result.loglik) and np.all(np.isfinite(params)) and min(params) > 0:
        return result
    return None


def half_year_results(panel, models, fit, start, end):
    periods = pd.period_range(start, end, freq="M")
    halves = sorted({f"{m.year}-H{1 if m.month <= 6 else 2}" for m in periods})
    dates = pd.DatetimeIndex(panel.day)
    labels = dates.year.astype(str) + np.where(dates.month <= 6, "-H1", "-H2")
    subfits = {model: [] for model in models}
    rows = []
    for half in halves:
        rows_in_half = np.flatnonzero(labels == half)
        n_days = len(np.unique(panel.day[rows_in_half]))
        for model in models:
            # With fewer residual degrees of freedom than structural parameters,
            # the subperiod cannot identify the model after profiling daily V.
            if len(rows_in_half) - n_days <= len(ACTIVE[model]) or n_days < 2:
                rows.append(dict(period=half, model=model, n_trades=len(rows_in_half),
                                 n_wednesdays=n_days, status="insufficient_sample"))
                continue
            result = fit(panel.take(rows_in_half), model)
            rows.append(dict(period=half, **option_row(model, result, len(rows_in_half))))
            subfits[model].append(result)
    stability = [stability_wald(model, subfits[model], len(halves)) for model in models]
    return rows, stability


def stability_wald(model, subfits, expected):
    """Joint equality of natural-scale θ across disjoint Wednesday clusters."""
    row = {"model": model, "method": "cluster_robust_wald_disjoint_half_years",
           "status": "incomplete_halves", "statistic": None, "df": None, "p": None}
    if expected < 2 or len(subfits) != expected or any(not fit.success for fit in subfits):
        return row
    k = len(ACTIVE[model])
    if any(fit.covariance is None or fit.covariance.shape != (k, k)
           or set(fit.se) != set(ACTIVE[model]) or not np.isfinite(fit.covariance).all() for fit in subfits):
        return dict(row, status="covariance_unavailable")
    if any(fit.at_bounds for fit in subfits):
        return dict(row, status="estimate_at_bound")
    matrix = np.hstack([-np.tile(np.eye(k), (expected - 1, 1)), np.eye((expected - 1) * k)])
    params = np.array([getattr(fit.params, name) for fit in subfits for name in ACTIVE[model]])
    contrast = matrix @ params
    covariance_blocks = []
    for fit in subfits:
        names = list(fit.se)
        idx = [names.index(name) for name in ACTIVE[model]]
        covariance_blocks.append(fit.covariance[np.ix_(idx, idx)])
    covariance = matrix @ block_diag(*covariance_blocks) @ matrix.T
    df = len(contrast)
    scales = np.sqrt(np.maximum(np.diag(covariance), 0))
    if np.any(scales == 0):
        return dict(row, status="singular_covariance")
    try:
        chol = np.linalg.cholesky(covariance / np.outer(scales, scales))
    except np.linalg.LinAlgError:
        return dict(row, status="singular_covariance")
    z = np.linalg.solve(chol, contrast / scales)
    wald = z @ z
    return dict(row, status="ok", statistic=wald, df=df, p=chi2.sf(wald, df))


def _bootstrap_draw(sample, *, starts, cir_models, first, block_length, year_days, fit, fit_cir):
    results = {}
    for model, start in starts.items():
        draw = fit(sample, model, start=start, compute_se=False)
        if not draw.success:
            continue
        values = [getattr(draw.params, name) for name in ACTIVE[model]]
        gap = None
        if model in cir_models:
            weeks = (draw.days - first).astype(int) // 7
            valid = (np.diff(weeks) == 1) & (np.diff(weeks // block_length) == 0)
            series = try_cir(fit_cir, draw.days, draw.variance, year_days, compute_se=False,
                             valid_transitions=valid)
            if series is not None:
                gap = [getattr(draw.params, p) - getattr(series, p) for p in CIR_PARAMETERS]
        results[model] = values, gap
    return results


def bootstrap_parameters(panel, fitted, fit, resample, fit_cir, config, year_days, cir, *, jobs=1, checkpoint=None):
    """Refit each whole-week draw once, preserving draw order and block seams."""
    bootstrap = config["estimation"]["bootstrap"]
    repetitions = bootstrap["repetitions"]
    starts = {m: result.params for m, result in fitted.items() if ACTIVE[m] and result.success}
    estimates = {model: [] for model in starts}
    gaps = {model: [] for model in cir}
    if starts and repetitions:
        block = bootstrap["block_length_weeks"]
        samples = resample(panel, repetitions=repetitions, block_length_weeks=block, seed=config["seed"])
        worker = partial(_bootstrap_draw, starts=starts, cir_models={m for m in cir if cir[m] is not None},
                         first=panel.day.min(), block_length=block, year_days=year_days, fit=fit, fit_cir=fit_cir)
        bank = None
        if checkpoint is not None:
            folder, inputs_key = checkpoint
            key = json_digest({"fit_inputs": inputs_key, "starts": {name: asdict(value) for name, value in starts.items()},
                               "cir_models": sorted(worker.keywords["cir_models"])})
            bank = folder / key
            bank.mkdir(parents=True, exist_ok=True)

        def persist(index, result):
            if bank is not None:
                serializable = {model: [list(map(float, values)), None if gap is None else list(map(float, gap))]
                                for model, (values, gap) in result.items()}
                write_checked(bank / f"draw-{index:04d}.json", {"key": key, "draw": index, "result": serializable})

        with ExitStack() as stack:
            executor = None if jobs == 1 else stack.enter_context(ProcessPoolExecutor(max_workers=jobs))
            # Keep the full set of resampled trade panels out of the parent process's memory.
            for batch in batched(enumerate(samples), 2 * jobs):
                completed, pending = {}, {}
                for index, sample in batch:
                    if bank is not None:
                        try:
                            saved = read_checked(bank / f"draw-{index:04d}.json")
                            if saved["key"] == key and saved["draw"] == index:
                                completed[index] = saved["result"]
                                continue
                        except (OSError, ValueError, KeyError, TypeError):
                            pass
                    if executor is None:
                        result = worker(sample)
                        persist(index, result)
                        completed[index] = result
                    else:
                        pending[executor.submit(worker, sample)] = index
                for future in as_completed(pending):
                    index = pending[future]
                    result = future.result()
                    persist(index, result)
                    completed[index] = result
                for index, _ in batch:
                    draw = completed[index]
                    for model, (values, gap) in draw.items():
                        estimates[model].append(values)
                        if gap is not None:
                            gaps[model].append(gap)
                    if bank is not None and ((index + 1) % 20 == 0 or index + 1 == repetitions):
                        print(f"WP4 weekly bootstrap: {index + 1}/{repetitions} draws saved or restored", flush=True)
    return estimates, gaps, repetitions


def dvol_evz_series(cache, currency):
    dvol = pd.read_parquet(cache / "deribit_dvol.parquet")
    vol = pd.read_parquet(cache / "fred.parquet")
    return {
        f"{currency}_DVOL": dvol.loc[dvol["currency"].eq(currency), ["date", "close"]].rename(columns={"close": "iv"}),
        "EVZ": vol.loc[vol["series"].eq("EVZCLS"), ["date", "value"]].rename(columns={"value": "iv"}),
    }


def supplemental_cir(series, fit_cir, year_days):
    rows = []
    for name, quotes in series.items():
        quotes = quotes.assign(date=pd.to_datetime(quotes["date"], utc=True)).dropna(subset=["iv"])
        weekly = quotes.loc[quotes["date"].dt.day_of_week.eq(2) & quotes["iv"].gt(0)].sort_values("date")
        if weekly["date"].duplicated().any():
            raise ValueError(f"Duplicate Wednesday observations in {name}")
        result = try_cir(fit_cir, weekly["date"].to_numpy(dtype="datetime64[D]"), (weekly["iv"] / 100)**2, year_days)
        row = dict(series=name, n_wednesdays=len(weekly), status="ok" if result else "cir_unavailable")
        if len(weekly):
            row.update(first_date=weekly["date"].iloc[0].date(), last_date=weekly["date"].iloc[-1].date())
        if result is not None:
            row.update(alpha=result.alpha, beta=result.beta, sigma_v=result.sigma_v, lnL=result.loglik,
                       half_life_months=12 * np.log(2) / result.beta,
                       **{f"{p}_se": result.se[p] for p in CIR_PARAMETERS})
        rows.append(row)
    return rows


def speech_values(frame, table2, fitted, cir, stability, reference, table1_maxdiff, panel_simulations, extra):
    rows = []

    def add(key, value, raw=None):
        rows.append(dict(key=f"us.{key}", value=value, raw=raw))

    dates = pd.to_datetime(frame["date"])
    add("n_trades", f"{len(frame):,}", len(frame))
    add("n_wednesdays", str(dates.nunique()), dates.nunique())
    add("period", f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
    if table1_maxdiff is not None:
        add("table1.maxdiff", format_number(table1_maxdiff), table1_maxdiff)
    if panel_simulations is not None:
        for key, world, field in (("sims.J.reject_svc", "J", "svc_empirical_p_rate"),
                                  ("sims.SV.size", "SV", "svc_empirical_p_rate"),
                                  ("sims.SV.false_jump", "SV", "jump_empirical_p_rate")):
            rate = panel_simulations.at[world, field]
            if np.isfinite(rate):
                add(key, f"{rate:.1%}", rate)
    if table2["lnL"].notna().all():
        ranking = table2.set_index("model")["lnL"]
        models = table2.sort_values("lnL")["model"].tolist()
        groups = [" = ".join(group["model"]) for _, group in table2.groupby("lnL")]
        expected = reference["table2"]["ranking_lnL"]
        add("lnL.ranking_text", " < ".join(groups))
        add("lnL.ranking_match", "matches" if expected == models and ranking.nunique() == len(models) else "differs from")
    if cir.get("SV") is not None:
        a, b = fitted["SV"].params.sigma_v, cir["SV"].sigma_v
        for key, raw in [("sv.sigma_v_options", a), ("sv.sigma_v_series", b),
                         ("sv.ratio", a / b), ("t5.sv.ratio", a / b)]:
            add(key, format_number(raw), raw)
    for row in stability:
        if row["model"] == "SV" and row["p"] is not None:
            add("stability.p", format_number(row["p"]), row["p"])
            add("stability.verdict", "rejected" if row["p"] < 0.05 else "not rejected")
    for key, (value, raw) in extra.items():
        add(key, value, raw)
    return pd.DataFrame(rows, columns=["key", "value", "raw"], dtype=object)


def write_markdown(path, comparison, n_trades, dates):
    columns = ["id", "metric", "paper", "ours", "comparison"]
    header = ["# Bates (1996) и основной анализ Deribit", "",
              f"Панель содержит {n_trades:,} сделок за {len(dates)} сред. "
              f"Период с {dates[0]} по {dates[-1]}.", "",
              "На Deribit торгуются европейские опционы на BTC круглосуточно. В статье использованы "
              "американские опционы на немецкую марку, дневное окно и 372 среды. "
              "Различаются рынок, выборка и метод оценки. Эти различия ограничивают переносимость выводов.", "",
              "| ID | Метрика | Bates | Deribit | Сопоставление |", "|---|---|---|---|---|"]
    rows = ["| " + " | ".join(str(row[col]).replace("|", r"\|") for col in columns) + " |"
            for row in comparison.to_dict("records")]
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")


def analyze(panel_result, config, reference, out, *, factory, fit, fit_cir, resample,
            digitized=None, longer_series=None, table1_maxdiff=None, panel_simulations=None, return_tables=(None, None),
            jobs=1, fit_progress=None, bootstrap_checkpoint=None):
    """Write WP4 outputs for an already materialized primary option panel."""
    start = perf_counter()
    frame = panel_result.panel.reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    sample = config["sample"]
    year_days = sample["year_basis_days"]
    models = config["estimation"]["models"]
    checks = []
    timings = {}

    def check(name, passed, detail):
        checks.append(dict(check=name, status="ok" if passed else "unavailable", detail=detail))

    def timed(stage):
        nonlocal start
        finish = perf_counter()
        timings[stage] = finish - start
        start = finish

    panel = option_panel(frame, factory)
    dates = np.unique(panel.day)
    fitted, preliminary = {}, []
    for model in models:
        result = fit(panel, model)
        fitted[model] = result
        if fit_progress is not None:
            preliminary.append(fit_row(model, result, result.sse, with_sigma_v="sigma_v" in ACTIVE[model]))
            fit_progress(preliminary, dates=dates, n_trades=len(frame))
            print(f"WP4 preliminary market fit: {model}, success={result.success}", flush=True)
    rows = [option_row(model, result, len(frame)) for model, result in fitted.items()]
    for model, result in fitted.items():
        check(f"fit_{model}", result.success, result.message)
    timed("full_panel_fits")
    paths = [pd.DataFrame({"model": model, "date": fit_result.days, "variance": fit_result.variance})
             for model, fit_result in fitted.items() if fit_result.success]
    variance_paths = pd.concat(paths or [pd.DataFrame(columns=["model", "date", "variance"])], ignore_index=True)
    variance_paths.to_csv(out / "variance_paths.csv", index=False)
    panel_result.audit.to_csv(out / "data_audit.csv", index=False)
    panel_result.coverage.to_csv(out / "panel_coverage.csv", index=False)
    pd.DataFrame([{"currency": sample["primary_currency"], "sigma_atm": panel_result.sigma_atm,
                   "n_calibration_trades": panel_result.calibration_n}]).to_csv(out / "panel_calibration.csv", index=False)
    cells = residual_cells(frame, fitted["SVJD"], sample["maturities"]["group_split_days_inclusive"],
                           year_days, sample["moneyness"]["bin_edges"])
    cells.to_csv(out / "table3.csv", index=False)
    halves, stability = half_year_results(panel, ("SV", "SVJD"), fit, sample["start_date"], sample["end_date"])
    pooled_rows = [dict(period="full_sample", **row) for row in rows if row["model"] in ("SV", "SVJD")]
    pd.DataFrame(pooled_rows + halves).to_csv(out / "table4.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "table4_stability.csv", index=False)
    timed("half_year_fits")

    cir = {}
    for model in ("SV", "SVJD"):
        result = fitted[model]
        cir[model] = try_cir(fit_cir, result.days, result.variance, year_days) if result.success else None
        check(f"CIR_{model}", cir[model] is not None, "Exact transition likelihood using observed date gaps")
    svjd = fitted["SVJD"]
    svjd_cir = cir["SVJD"]
    if svjd.success and svjd_cir is not None:
        path = variance_paths.loc[variance_paths["model"].eq("SVJD"), ["date", "variance"]]
        path.to_csv(out / "variance_svjd.csv", index=False)
        params = {name: float(getattr(svjd.params, name)) for name in ACTIVE["SVJD"]}
        # WP3 estimates the physical mean-reversion rate, starting at its CIR fit.
        params["beta"] = float(svjd_cir.beta)
        (out / "option_params_svjd.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    boot, gaps, repetitions = bootstrap_parameters(panel, fitted, fit, resample, fit_cir, config, year_days, cir,
                                                  jobs=jobs, checkpoint=bootstrap_checkpoint)
    for row in rows:
        model = row["model"]
        if model in boot:
            draws = boot[model]
            row.update(bootstrap_requested=repetitions, bootstrap_successful=len(draws))
            if len(draws) >= 2:
                for name, se in zip(ACTIVE[model], np.std(draws, axis=0, ddof=1)):
                    col = "beta_star" if name == "beta" else name
                    row[col + "_se_bootstrap"] = se
    table2 = pd.DataFrame(rows)
    table2.to_csv(out / "table2.csv", index=False)
    table5 = [row for model, result in cir.items()
              for row in cir_rows(model, fitted[model], result, np.asarray(gaps[model]), repetitions)]
    pd.DataFrame(table5).to_csv(out / "table5.csv", index=False)
    if longer_series:
        pd.DataFrame(supplemental_cir(longer_series, fit_cir, year_days)).to_csv(out / "table5_long_series.csv", index=False)
    timed("cir_and_bootstrap")

    returns_stats, returns_speech = return_comparison(*return_tables)
    stats = {"table1_maxdiff": table1_maxdiff, **returns_stats}
    methods = []
    for row in stability:
        if row["p"] is not None:
            decision = "отвергается" if row["p"] < 0.05 else "не отвергается"
            methods.append(f"{row['model']}: p = {format_number(row['p'])}, {decision} при 5%")
        check(f"stability_{row['model']}", row["status"] == "ok", row["status"])
    if methods:
        stats["R11"] = {"ours": ", ".join(methods),
                        "comparison": "Кластерный Wald по полугодиям. У Bates тест на двухлетних периодах по NL-GLS."}
    for key in ("R7", "R8", "R9", "R12", "R13", "R14"):
        source = "Joint constrained option fits (U3)" if int(key[1:]) < 10 else "Verified BTC return results (WP3)"
        check(key, key in stats, source)
    for model in cir:
        matched = len(gaps[model])
        check(f"paired_bootstrap_{model}", repetitions >= 2 and matched == repetitions,
              f"{matched}/{repetitions} paired estimates available; Table 5 Wald is a diagnostic")
    comparison = paper_comparison(reference, table2, cells, cir, fitted, stats)
    comparison.to_csv(out / "paper_vs_us.csv", index=False)
    write_markdown(out / "paper_vs_us.md", comparison, len(frame), np.unique(panel.day))
    speech = speech_values(frame, table2, fitted, cir, stability, reference, table1_maxdiff,
                           panel_simulations, returns_speech)
    speech.to_csv(out / "speech_values.csv", index=False)
    sv = fitted["SV"]
    paper = read_figure3(digitized) if digitized is not None else None
    can_plot = sv.success and min(sv.params.alpha, sv.params.beta, sv.params.sigma_v) > 0
    if can_plot:
        figure3(out, sv, paper, cir.get("SV"))
    check("figure3_btc", can_plot, "Requires a converged SV fit with positive gamma parameters")
    check("figure3_paper", can_plot and paper is not None, "Side-by-side requires the digitized scan values")
    pd.DataFrame(checks).to_csv(out / "analysis_checks.csv", index=False)
    timed("reports")
    return timings


def verified_stage_file(out, stages, relative, inputs):
    """Use a same-run upstream artifact when its recorded inputs and output agree."""
    manifest_path = out / "run_manifest.json"
    if not manifest_path.is_file() or not out.is_relative_to(ROOT):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(manifest.get("stages", {}).get(name, {}).get("status") != "success" for name in stages):
        return None
    relevant = {str(path.relative_to(ROOT)): sha256(path) for path in inputs if path.is_relative_to(ROOT)}
    checked = manifest["input_sha256"]
    if any(checked.get(name) != digest for name, digest in relevant.items()):
        raise ValueError(f"The recorded {relative} inputs differ from the current preregistered run")
    path = out / relative
    name = str(path.relative_to(ROOT))
    owner = manifest["stages"][stages[-1]]
    outputs = owner.get("output_sha256", manifest.get("output_sha256", {}))
    if path.is_file() and outputs.get(name) == sha256(path):
        return path
    return None


def run_market(config_path, out, simulations, forward_audit, returns_directory, *, jobs=1, cache=None):
    start = perf_counter()
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise ValueError(f"Missing config {config_path}")
    inputs = verify_preregistration(config_path, ROOT)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cache = market_cache(ROOT, config, cache)
    historical_run = historical(config)
    inputs |= verify_archive(cache, config["sample"], config_path if historical_run else None)
    inputs |= verify_forward_audit(forward_audit, cache, ROOT, config_path)
    forward_report = json.loads((forward_audit / "manifest.json").read_text(encoding="utf-8")) if historical_run else {}
    simulation_files, panel_simulations = verify_simulations(simulations, config, config_path, ROOT)
    inputs |= simulation_files
    from .analysis_panel import load_analysis_panel
    from .estimate import OptionPanel, fit, wednesday_bootstrap_panels
    from .pricing_checks import TABLE1_TOLERANCE_CENTS, table1_checks
    from .vol_timeseries import fit_cir

    out = out.resolve()
    reference = yaml.safe_load((ROOT / REFERENCE).read_text(encoding="utf-8"))
    arbitration = pd.read_csv(forward_audit / "data_audit.csv")
    original_iv = original_iv_summary(arbitration, config["sample"])
    pricing_paths = [ROOT / path for path in ("src/pricing.py", "src/pricing_checks.py", "tests/test_pricing.py")]
    prices = verified_stage_file(out, ("tests", "pricing"), "table1_fourier.csv", pricing_paths)
    if prices is not None:
        inputs.add(prices)
    else:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_pricing.py"], cwd=ROOT, check=True)
    # Recompute the 25 prices to compare the current pricer with the frozen reference.
    audit = table1_checks()
    if len(audit) != 25 or not all(row["within_tolerance"] for row in audit):
        raise ValueError(f"Market fit blocked because the current WP1 Table 1 check exceeds {TABLE1_TOLERANCE_CENTS} cents")
    maxdiff = max(row["abs_diff_cents"] for row in audit)
    inputs |= {ROOT / REFERENCE, ROOT / "tests/test_pricing.py"}
    inputs.update((ROOT / "src").glob("*.py"))
    digitized = ROOT / DIGITIZED
    if digitized.is_file():
        inputs.add(digitized)
    return_paths = []
    for name in ("table6_tests.csv", "table7.csv"):
        path = (returns_directory / name if returns_directory is not None else
                verified_stage_file(out, ("timeseries",), f"timeseries/{name}", [config_path]))
        return_paths.append(path if path is not None and path.is_file() else None)
    inputs.update(path for path in return_paths if path is not None)
    cuda_provenance = out / "cuda_provenance.json"
    if cuda_provenance.is_file():
        inputs.add(cuda_provenance)
    initial_hashes = {path: sha256(path) for path in sorted(inputs)}
    input_hashes = {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest
                    for path, digest in initial_hashes.items()}
    panel = load_analysis_panel(cache, config_path)
    series = dvol_evz_series(cache, config["sample"]["primary_currency"])
    return_tables = tuple(pd.read_csv(path) if path is not None else None for path in return_paths)
    load_seconds = perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".wp4.lock").open("a") as lock, TemporaryDirectory(prefix=".wp4-", dir=out) as stage:
        fcntl.flock(lock, fcntl.LOCK_EX)
        analysis_manifest = out / "analysis_manifest.json"
        require_separate_result(analysis_manifest, config)
        preliminary = out / "point_fit_preliminary.json"
        require_separate_result(preliminary, config)
        provenance = {"run_id": out.name, "sample_design": config.get("historical", {}).get("design"),
                      "config_sha256": initial_hashes[config_path], "input_sha256": input_hashes}
        if historical_run:
            provenance.update(archive_status=forward_report["run_status"], archive_coverage=forward_report["archive_coverage"])
        stage = Path(stage)
        timings = analyze(panel, config, reference, stage, factory=OptionPanel, fit=fit, fit_cir=fit_cir,
                          resample=wednesday_bootstrap_panels, digitized=digitized, longer_series=series,
                          table1_maxdiff=maxdiff, panel_simulations=panel_simulations, return_tables=return_tables, jobs=jobs,
                          fit_progress=partial(write_fit_progress, preliminary, provenance),
                          bootstrap_checkpoint=(out / ".checkpoints/wp4", json_digest(provenance)))
        arbitration.to_csv(stage / "analysis_iv_conventions.csv", index=False)
        if any(sha256(path) != digest for path, digest in initial_hashes.items()):
            raise ValueError("WP4 inputs changed during the analysis; staged outputs were discarded")
        previous = json.loads(analysis_manifest.read_text(encoding="utf-8")) if analysis_manifest.is_file() else {}
        outputs = {path.name: sha256(path) for path in stage.iterdir()}
        known_optional = {"figure3.csv", "figure3.png", "figure3_comparison.pdf", "table5_long_series.csv",
                          "variance_svjd.csv", "option_params_svjd.yaml"}
        for name in (set(previous.get("outputs", ())) - outputs.keys()) & known_optional:
            (out / name).unlink(missing_ok=True)
        for path in stage.iterdir():
            path.replace(out / path.name)
        manifest = {"run_id": out.name, "seed": config["seed"], "input_sha256": input_hashes,
                    "outputs": outputs, "elapsed_seconds_by_stage": {"verify_and_load": load_seconds} | timings,
                    "original_primary_iv_audit": original_iv,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat()}
        if historical_run:
            manifest.update(sample_design=config["historical"]["design"], archive_status=forward_report["run_status"],
                            archive_coverage=forward_report["archive_coverage"], simulation_validation=KNOWN_SIMULATION_DESIGN)
        manifest_path = stage / analysis_manifest.name
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_path.replace(analysis_manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="normalized Deribit and FRED cache directory")
    parser.add_argument("--simulations-dir", type=Path, help="directory containing the WP2 simulation results")
    parser.add_argument("--timeseries-dir", type=Path, help="directory containing completed WP3 tables for this sample")
    parser.add_argument("--forward-audit-dir", type=Path, help="directory containing the amended WP0 convention audit")
    parser.add_argument("--jobs", type=int, default=1, help="parallel whole-week bootstrap workers")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        local_simulations = args.out_dir / "simulations"
        simulations = args.simulations_dir or (local_simulations if local_simulations.is_dir()
                                               else ROOT / "results/simulations")
        returns_directory = args.timeseries_dir.resolve() if args.timeseries_dir else None
        local_forward = args.out_dir / "forward_audit"
        forward_audit = args.forward_audit_dir or (local_forward if local_forward.is_dir()
                                                   else ROOT / "results/forward_audit")
        run_market(args.config, args.out_dir, simulations.resolve(), forward_audit.resolve(), returns_directory,
                   jobs=args.jobs, cache=args.cache)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"WP4: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
