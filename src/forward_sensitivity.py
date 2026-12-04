"""Re-estimate R3–R9 on four forward definitions and their shared support."""

import argparse
from collections.abc import Mapping
import fcntl
from functools import partial
from hashlib import sha256 as hash_bytes
from importlib import import_module
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from .analysis_panel import load_analysis_panel
from .analysis_tables import ACTIVE, half_life, option_row
from .estimate import OptionPanel, fit
from .forward_audit import imply_forward, parent_units
from .run_analysis import ROOT, option_panel, sha256, try_cir, verify_archive, verify_preregistration
from .vol_timeseries import fit_cir


PRIMARY, NEAREST, PARITY, IV = METHODS = (
    "primary_index_times_basis", "nearest_futures_trade_5min", "call_put_parity", "crossfit_iv_implied",
)
SUPPORTS = ("method_specific", "common")
CASES = tuple((method, support) for method in METHODS for support in SUPPORTS)
BUCKET = ["currency", "date", "expiry", "utc_minute"]
JOINT_FIELDS = {
    "R7": ("svc_lr", "svc_p"),
    "R8": ("svjdc_lam", "svjdc_delta", "svjdc_sqrt_vjump", "svjdc_jump_share"),
    "R9": ("jumps_lr", "jumps_p"),
}
AMENDMENT = Path("docs/preregistration/forward_amendment.yaml")


def _trade_ids(rows):
    if "trade_id" not in rows:
        raise ValueError("Forward sensitivity requires trade IDs")
    ids = rows["trade_id"].astype("string")
    keys = pd.MultiIndex.from_arrays([rows["currency"], ids])
    if ids.isna().any() or ids.str.strip().eq("").any() or keys.has_duplicates:
        raise ValueError("Forward sensitivity requires unique nonempty trade IDs within each currency")
    return ids


def _event_folds(rows, events):
    """A deterministic split uses only identifiers and never price or IV."""
    keys = rows["currency"].astype(str) + "\0" + events
    folds = {key: hash_bytes(key.encode()).digest()[0] % 2 for key in keys.unique()}
    return keys.map(folds)


def _parity_quotes(donors):
    keys = [*BUCKET, "fold", "strike"]
    donors = donors.loc[donors["option_type"].ne("C") | donors["price"].lt(1)]
    by_event = donors.groupby([*keys, "event", "option_type"], observed=True)["price"].median()
    by_event = by_event.reset_index()
    # A two-sided event at one strike cannot supply an independent C/P pair.
    both_sides = by_event.duplicated([*keys, "event"], keep=False)
    sides = by_event.loc[~both_sides].groupby([*keys, "option_type"], observed=True)["price"].median()
    sides = sides.unstack("option_type").reindex(columns=["C", "P"])
    # For coin-denominated undiscounted premiums C - P = 1 - K/F.
    denominator = 1 - sides["C"] + sides["P"]
    parity = sides.index.get_level_values("strike") / denominator.where(denominator.gt(0))
    parity = parity.where(np.isfinite(parity) & parity.gt(0))
    return parity.groupby(level=[*BUCKET, "fold"]).median().rename("forward")


def _iv_quotes(donors, year_days, min_peers):
    implied = imply_forward(donors["price"], donors["strike"], donors["maturity_days"] / year_days,
                            donors["iv"].where(donors["iv"].gt(0)), donors["option_type"].eq("C"),
                            index_price=donors["index_price"])
    donors = donors.assign(implied=implied).dropna(subset=["implied"])
    keys = [*BUCKET, "fold"]
    by_event = donors.groupby([*keys, "event"], observed=True)["implied"].median()
    buckets = by_event.groupby(level=keys).agg(["median", "size"])
    return buckets["median"].where(buckets["size"].ge(min_peers)).rename("forward")


def independent_forward(rows, *, method, year_days, min_peers):
    """One forward per currency/date/expiry/minute and held-out event fold.

    All rows in the evaluation fold share the estimate from the opposite fold.
    Missing donor support yields NaN even if the target has a reported IV.
    """
    if method not in (PARITY, IV) or min_peers < 2 or not (np.isfinite(year_days) and year_days > 0):
        raise ValueError("Expected parity or IV, a positive year basis and at least two independent IV donors")
    if rows.empty:
        return pd.Series(index=rows.index, dtype=float)
    _trade_ids(rows)
    events = parent_units(rows).dropna()
    known = rows.loc[events.index]
    donors = known.assign(utc_minute=known["timestamp_utc"].dt.floor("min"), event=events,
                          fold=_event_folds(known, events))
    quotes = _parity_quotes(donors) if method == PARITY else _iv_quotes(donors, year_days, min_peers)
    targets = donors.assign(fold=1 - donors["fold"])
    return targets.join(quotes, on=[*BUCKET, "fold"], validate="many_to_one")["forward"].reindex(rows.index)


def build_panels(config, config_path, cache, amendment):
    sample = config["sample"]
    providers = {PRIMARY: sample["forward"]["primary"], NEAREST: sample["forward"]["robustness"]}
    if sample["forward"]["max_match_minutes"] != 5:
        raise ValueError("The nearest-futures sensitivity requires the frozen five-minute tolerance")
    for method in (PARITY, IV):
        providers[method] = partial(independent_forward, method=method, year_days=sample["year_basis_days"],
                                    min_peers=amendment["crossfit"]["min_peer_count"])
    return {method: load_analysis_panel(cache, config_path, forward_method=provider)
            for method, provider in providers.items()}


def _support(panels):
    counts = {}
    frames = {}
    for method, result in panels.items():
        frame = result.panel.copy()
        frame["trade_id"] = _trade_ids(frame)
        frames[method] = frame.set_index("trade_id", drop=False)
        selection = result.audit.set_index("stage").loc["missing_forward"]
        counts[method] = int(selection["n_before"]), int(selection["n_after"])
    if len({eligible for eligible, _ in counts.values()}) != 1:
        raise ValueError("Forward variants disagree on the method-independent trade population")
    common = frames[PRIMARY].index
    for frame in frames.values():
        common = common.intersection(frame.index, sort=False)
    return frames, counts, common


def joint_statistics(panel, config, fitted, *, jobs=1):
    """Use the joint LR bootstrap whenever U3 is installed in this checkout."""
    try:
        joint = import_module(".joint_fit", __package__)
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.joint_fit":
            raise
        return None
    if not hasattr(joint, "joint_comparison"):
        return None
    repetitions = 199  # U3's default for each null simulation.
    comparison = joint.joint_comparison(
        panel, year_basis=config["sample"]["year_basis_days"], sv_fit=fitted.get("SV"),
        svjd_fit=fitted.get("SVJD"), bootstrap_repetitions=repetitions, seed=config["seed"], workers=jobs,
    )
    statistics = {}
    for test, alternative, prefix in ((comparison.r7, comparison.sv_unrestricted, "svc"),
                                      (comparison.r9, comparison.svjdc, "jumps")):
        if test is None or not comparison.svc.success or not alternative.success:
            continue
        if np.isfinite(test.statistic):
            statistics[f"{prefix}_lr"] = test.statistic
        statistics[f"{prefix}_bootstrap_completed"] = test.bootstrap_completed
        if np.isfinite(test.p_value):
            statistics[f"{prefix}_p"] = test.p_value
    if comparison.svjdc.success:
        params = comparison.svjdc.params
        jump_sd = comparison.svjdc.sqrt_jump_variance
        jump_variance = jump_sd**2
        share = jump_variance / (jump_variance + params.alpha / params.beta)
        statistics.update(svjdc_lam=params.lam, svjdc_delta=params.delta,
                          svjdc_sqrt_vjump=jump_sd, svjdc_jump_share=share)
    return statistics


def grouped_jump_p(frame, config, *, cached_summary=None, jobs=1):
    """Calibrate the separate jump-presence test on the current panel's strikes and errors."""
    try:
        inference = import_module(".btc_jump_inference", __package__)
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.btc_jump_inference":
            raise
        return None
    if not hasattr(inference, "analyze_panel"):
        return None
    summary = cached_summary
    if summary is not None:
        digest = inference._panel_digest(option_panel(frame, OptionPanel), frame["group_id"])
        if digest != summary.get("panel_sha256"):
            summary = None
    if summary is None:
        try:
            summary, _ = inference.analyze_panel(frame, config, profile=False, jobs=jobs)
        except inference.InferenceUnavailable:
            return None
    p = summary.get("p_value")
    rejects = summary.get("jump_test_rejects")
    if p is None or not np.isfinite(p) or not isinstance(rejects, (bool, np.bool_)):
        return None
    if rejects != (p < config["reporting"]["jump_test_alpha"]):
        raise ValueError("Grouped jump test decision disagrees with its p-value")
    return p


def _evaluate(frame, config, *, estimate, estimate_cir, fit_joint, size_recovery_passed, fit_jump_presence):
    fitted = {}
    model_rows = []
    models = config["estimation"]["models"]
    n_days = frame["date"].nunique()
    panel = option_panel(frame, OptionPanel) if len(frame) else None
    for model in models:
        if n_days < 2 or len(frame) - n_days <= len(ACTIVE[model]):
            model_rows.append(dict(model=model, status="insufficient_sample", n_trades=len(frame),
                                   n_wednesdays=n_days, lnL=None))
            continue
        result = estimate(panel, model, compute_se=False)
        model_rows.append(option_row(model, result, len(frame)))
        if result.success and np.isfinite(result.loglik):
            fitted[model] = result

    metrics = []

    def record(id_, metric, value, missing="fit_unavailable", **details):
        metrics.append(dict(id=id_, metric=metric, value=value, status="ok" if value is not None else missing,
                            **details))

    ranking = None
    if len(fitted) == len(models):
        scores = pd.Series({name: result.loglik for name, result in fitted.items()})
        ranking = " < ".join(" = ".join(group.index) for _, group in scores.groupby(scores))
    record("R3", "ascending_pseudo_loglikelihood_order", ranking)
    gap = fitted["SV"].loglik - fitted["DVJD"].loglik if {"SV", "DVJD"} <= fitted.keys() else None
    record("R4", "sv_minus_dvjd_pseudo_loglikelihood", gap)
    record("R4", "sv_above_dvjd", bool(gap > 0) if gap is not None else None)

    sv = fitted.get("SV")
    cir = try_cir(estimate_cir, sv.days, sv.variance, config["sample"]["year_basis_days"],
                  compute_se=False) if sv is not None else None
    option_sigma = sv.params.sigma_v if sv is not None else None
    series_sigma = cir.sigma_v if cir is not None else None
    ratio = option_sigma / series_sigma if option_sigma is not None and series_sigma else None
    option_half_life = half_life(sv.params.beta) if sv is not None else None
    series_half_life = half_life(cir.beta) if cir is not None else None
    half_life_ratio = (option_half_life / series_half_life
                       if option_half_life is not None and series_half_life else None)
    for metric, value in (("option_sigma_v", option_sigma), ("series_sigma_v", series_sigma),
                          ("sigma_v_ratio", ratio), ("ratio_above_one", bool(ratio > 1) if ratio is not None else None)):
        record("R5", metric, value, "sv_or_cir_unavailable")
    for metric, value in (("option_half_life_months", option_half_life),
                          ("series_half_life_months", series_half_life), ("half_life_ratio", half_life_ratio),
                          ("ratio_above_one", bool(half_life_ratio > 1) if half_life_ratio is not None else None)):
        record("R6", metric, value, "sv_or_cir_unavailable")

    enough = n_days >= 5 and len(frame) - n_days > len(ACTIVE["SVJD"])
    joint = fit_joint(panel, config, fitted) if enough and fit_joint is not None else None
    status = ("insufficient_sample" if not enough else "joint_fit_unavailable" if joint is None
              else "joint_fit_or_calibration_failed")
    if joint is not None and not isinstance(joint, Mapping):
        raise ValueError("Joint estimation must return a mapping of R7–R9 statistics")
    joint = joint or {}
    reporting = config.get("reporting", {})
    jump_size_status = None
    presence_p = None
    if reporting.get("publish_jump_size_requires"):
        if not size_recovery_passed:
            jump_size_status = "constrained_size_recovery_unconfirmed"
        elif enough:
            presence_p = fit_jump_presence(frame, config) if fit_jump_presence is not None else None
            if presence_p is None or not np.isfinite(presence_p):
                jump_size_status = "grouped_jump_test_unavailable"
            elif not 0 <= presence_p <= 1:
                raise ValueError("Invalid grouped jump test p-value")
            elif presence_p >= reporting["jump_test_alpha"]:
                jump_size_status = "jump_test_has_not_rejected"
    validated = {}
    for id_, fields in JOINT_FIELDS.items():
        withheld = id_ == "R8" and jump_size_status is not None
        for field in fields:
            value = None if withheld else joint.get(field)
            if value is not None:
                value = float(value)
                if not np.isfinite(value) or value < 0 or (field.endswith("_p") and value > 1):
                    raise ValueError(f"Invalid joint estimation value for {field}")
                validated[field] = value
            details = {"jump_presence_p": presence_p} if id_ == "R8" else {}
            record(id_, field, value, jump_size_status if withheld else status, **details)
        if id_ in ("R7", "R9"):
            p = validated.get(fields[-1])
            record(id_, "reject_at_5pct", p < .05 if p is not None else None, status)
            count = joint.get(fields[0].removesuffix("_lr") + "_bootstrap_completed")
            record(id_, "joint_bootstrap_completed", count, status)
    p = validated.get("svc_p")
    rule = config["speech"]["variant_a"]
    variant = None
    if ratio is not None and p is not None:
        variant = "A" if ratio > rule["ratio_min_exclusive"] and p < rule["p_max_exclusive"] else "B"
    decision = dict(sigma_v_ratio=ratio, svc_p=p, variant=variant,
                    status="ok" if variant else "missing_joint_p_or_sigma_v_ratio")
    return model_rows, metrics, decision


def analyze_sensitivity(panels, config, *, estimate=fit, estimate_cir=fit_cir, fit_joint=joint_statistics,
                        size_recovery_passed=False, fit_jump_presence=None, checkpoint=None, cases=None):
    """Evaluate every case, or write selected cases through the checkpoint callback."""
    if set(panels) != set(METHODS):
        raise ValueError("All four preregistered forwards are required")
    if cases is not None and (not cases or not set(cases) <= set(CASES) or checkpoint is None):
        raise ValueError("Selected cases require registered method/support pairs and checkpoints")
    frames, counts, common = _support(panels)
    currency = config["sample"]["primary_currency"]
    if any(not frame["currency"].eq(currency).all() for frame in frames.values()):
        raise ValueError("Use a separate sensitivity report for each currency")

    evaluate = partial(_evaluate, config=config, estimate=estimate, estimate_cir=estimate_cir, fit_joint=fit_joint,
                       size_recovery_passed=size_recovery_passed, fit_jump_presence=fit_jump_presence)
    coverage, model_rows, metrics, decisions = [], [], [], []
    for method in METHODS:
        frame = frames[method]
        eligible, quoted = counts[method]
        coverage.append(dict(currency=currency, method=method, status="ok" if len(frame) else "empty_panel",
                             n_eligible=eligible, n_with_forward=quoted, n_retained=len(frame),
                             n_retained_wednesdays=frame["date"].nunique(), n_common=len(common),
                             forward_coverage=quoted / eligible if eligible else None,
                             retained_coverage=len(frame) / eligible if eligible else None,
                             common_coverage=len(common) / eligible if eligible else None))
        shared = frame if len(common) == len(frame) else frame.loc[common]
        own = None
        for support, subset in zip(SUPPORTS, (frame, shared)):
            if cases is not None and (method, support) not in cases:
                continue
            compute = (lambda: own) if subset is frame and own is not None else partial(evaluate, subset)
            result = compute() if checkpoint is None else checkpoint(method, support, subset, compute)
            if support == "method_specific":
                own = result
            fits, rows, decision = result
            keys = dict(currency=currency, method=method, support=support)
            model_rows.extend(keys | row for row in fits)
            metrics.extend(keys | row for row in rows)
            decisions.append(keys | decision)
    if cases is not None:
        return None
    changes = _changes(metrics, decisions)
    keys = ["currency", "trade_id", "date", "timestamp_utc", "expiry"]
    common_rows = frames[PRIMARY].loc[common, keys].reset_index(drop=True)
    return {"coverage.csv": pd.DataFrame(coverage), "common_support.csv": common_rows,
            "model_fits.csv": pd.DataFrame(model_rows), "r3_r9.csv": pd.DataFrame(metrics),
            "variants.csv": pd.DataFrame(decisions), "changes.csv": pd.DataFrame(changes)}


def _changes(metrics, decisions):
    rows = [*metrics, *(row | dict(id="A/B", metric="variant", value=row["variant"]) for row in decisions)]
    references = {(row["support"], row["id"], row["metric"]): row["value"]
                  for row in rows if row["method"] == PRIMARY}
    for row in rows:
        if row["method"] == PRIMARY:
            continue
        reference = references[row["support"], row["id"], row["metric"]]
        value = row["value"]
        status = "undetermined" if reference is None or value is None else "same" if reference == value else "changed"
        numerical = (isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
                     and isinstance(reference, (int, float, np.number)) and not isinstance(reference, bool))
        yield {key: row[key] for key in ("currency", "method", "support", "id", "metric")} | dict(
            primary_value=reference, value=value, difference=value - reference if numerical else None, status=status,
        )


def _read_grouped_test(analysis_dir, config_path):
    """Use a same-run grouped test only when its output and model code hashes match."""
    directory = analysis_dir / "btc_jump_inference"
    summary_path, manifest_path = (directory / name for name in ("jump_inference.json", "manifest.json"))
    if not summary_path.is_file() or not manifest_path.is_file():
        return None, set()
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        code = ("src/estimate.py", "src/pricing.py", "src/btc_jump_inference.py")
        if (summary["config_sha256"] == sha256(config_path)
                and manifest["outputs"][summary_path.name] == sha256(summary_path)
                and all(manifest["input_sha256"].get(name) == sha256(ROOT / name) for name in code)):
            return summary, {summary_path, manifest_path}
    except (OSError, KeyError, TypeError, ValueError):
        return None, set()
    return None, set()


def _verified_recovery(directory, config_path):
    result_path = directory / "identification.json"
    if not result_path.exists():
        return False, set()
    manifest_path = directory / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    result = json.loads(result_path.read_text())
    outputs = {name: directory / name for name in (
        "identification.json", "replications.csv", "summary.csv", "frequency_size.csv", "speech_values.csv",
    )}
    sources = {f"src/{name}.py": ROOT / "src" / f"{name}.py" for name in (
        "constrained_recovery", "estimate", "joint_fit", "pricing", "simulate", "vol_timeseries",
    )}
    for field, paths in (("output_sha256", outputs), ("code_sha256", sources)):
        if any(manifest.get(field, {}).get(name) != sha256(path) for name, path in paths.items()):
            raise ValueError(f"Constrained recovery {field} disagrees with the current run")
    if result.get("config_sha256") != sha256(config_path) or result["config_sha256"] != manifest.get("config_sha256"):
        raise ValueError("Constrained recovery used a different configuration")
    passed = result.get("size_identification_status") == "passes" and result.get("constrained_size_recovery_passes") is True
    return passed, {manifest_path, *outputs.values(), *sources.values()}


def _case_digest(frame):
    digest = hash_bytes(json.dumps(frame["trade_id"].tolist(), separators=(",", ":")).encode())
    for fields, dtype in (
        (("date", "timestamp_utc", "expiry"), "<M8[ns]"),
        (("maturity", "strike_over_forward", "rate", "premium_over_forward", "normalized_tick"), "<f8"),
        (("moneyness_bin", "group_id"), "<i8"),
        (("is_call",), "?"),
    ):
        for field in fields:
            digest.update(frame[field].to_numpy(dtype=dtype).tobytes())
    return digest.hexdigest()


def _read_checkpoint(path, key):
    try:
        record = json.loads(path.read_bytes())
        payload = record["payload"]
        if (record["key"] == key and isinstance(payload, str)
                and record["sha256"] == hash_bytes(payload.encode()).hexdigest()):
            return record, json.loads(payload)
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _write_checkpoint(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record) + "\n", encoding="utf-8")
    temporary.replace(path)


def _checkpoint_result(directory, provenance, method, support, frame, compute, *, sources=(), assemble_only=False):
    """Persist or import one checked panel result while the caller holds the run lock."""
    path = directory / f"{method}-{support}.json"
    key = provenance | {"method": method, "support": support, "panel_sha256": _case_digest(frame)}
    candidates = [_read_checkpoint(path, key), *(_read_checkpoint(source / path.name, key) for source in sources)]
    valid = [candidate for candidate in candidates if candidate is not None]
    if valid:
        record, result = valid[0]
        if any(other["sha256"] != record["sha256"] for other, _ in valid[1:]):
            raise ValueError(f"Conflicting valid forward checkpoints: {method}:{support}")
        if candidates[0] is None:
            _write_checkpoint(path, record)
        return result
    if assemble_only:
        raise ValueError(f"Missing or invalid forward checkpoint: {method}:{support}")
    result = compute()
    payload = json.dumps(result, default=np.generic.item, allow_nan=False)
    _write_checkpoint(path, {"key": key, "sha256": hash_bytes(payload.encode()).hexdigest(), "payload": payload})
    return result


def run_market(config_path, analysis_dir, out, *, jobs=1, cache=None, simulations=None, recovery=None,
               cases=None, checkpoint_sources=(), assemble_only=False):
    from .historical_design import COMPARISON_CONFIG, KNOWN_SIMULATION_DESIGN, historical, market_cache, require_separate_result
    from .pricing_checks import table1_checks
    from .run_analysis import verify_forward_audit, verify_simulations

    if cases is not None and assemble_only:
        raise ValueError("Selected cases and assemble-only are mutually exclusive")
    config_path = config_path.resolve()
    inputs = verify_preregistration(config_path, ROOT)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cache = market_cache(ROOT, config, cache)
    historical_run = historical(config)
    inputs |= verify_archive(cache, config["sample"], config_path if historical_run else None)
    simulation_files, _ = verify_simulations(simulations or analysis_dir / "simulations", config, config_path, ROOT)
    audit_dir = analysis_dir / "forward_audit"
    inputs |= simulation_files | verify_forward_audit(audit_dir, cache, ROOT, config_path)
    archive_record = json.loads((audit_dir / "manifest.json").read_text(encoding="utf-8")) if historical_run else {}
    recovery_config = ROOT / COMPARISON_CONFIG if historical_run else config_path
    recovery_path = ROOT / "results/constrained_recovery" if historical_run else analysis_dir / "constrained_recovery"
    recovery_error = None
    try:
        recovery_passed, recovery_inputs = _verified_recovery(recovery or recovery_path, recovery_config)
        inputs |= recovery_inputs
    except (OSError, KeyError, ValueError) as error:
        recovery_passed, recovery_error = False, str(error)
        logging.warning("R8 is unavailable: %s", error)
    grouped_summary, grouped_inputs = _read_grouped_test(analysis_dir, config_path) if recovery_passed else (None, set())
    inputs |= grouped_inputs
    amendment_path = ROOT / AMENDMENT
    inputs |= {config_path, amendment_path, *ROOT.glob("src/*.py"), *ROOT.glob("src/*.yaml")}
    input_hashes = {path: sha256(path) for path in inputs}
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    design = amendment["forward_sensitivity"]
    if (tuple(design["methods"]) != METHODS or design["filter_on_iv_agreement"] is not False
            or design["dependent_variable"] != "observed_trade_premium_times_index_divided_by_chosen_forward"):
        raise ValueError("The forward sensitivity amendment does not match the implemented design")
    audit = table1_checks()
    if len(audit) != 25 or not all(row["within_tolerance"] for row in audit):
        raise ValueError("WP1 Table 1 price check did not pass")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Forward sensitivity is already running in {out}") from error
        require_separate_result(out / "manifest.json", config)
        panels = build_panels(config, config_path, cache, amendment)
        if any(sha256(path) != digest for path, digest in input_hashes.items()):
            raise ValueError("Forward sensitivity inputs changed during panel construction")
        recorded_inputs = {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest
                           for path, digest in input_hashes.items()}
        directory = out / ".checkpoints"
        directory.mkdir(exist_ok=True)
        checkpoint = partial(_checkpoint_result, directory, {
            "input_sha256": recorded_inputs, "constrained_size_recovery_passes": recovery_passed,
        }, sources=checkpoint_sources, assemble_only=assemble_only)
        tables = analyze_sensitivity(panels, config, checkpoint=checkpoint, cases=cases, size_recovery_passed=recovery_passed,
                                     fit_joint=partial(joint_statistics, jobs=jobs),
                                     fit_jump_presence=partial(grouped_jump_p, cached_summary=grouped_summary, jobs=jobs))
        if cases is not None:
            if any(sha256(path) != digest for path, digest in input_hashes.items()):
                raise ValueError("Forward sensitivity inputs changed during estimation")
            return
        record = {
            "input_sha256": recorded_inputs,
            "option_donor_design": "two deterministic event folds per UTC minute/currency/expiry",
            "parity": "median across matched strikes of K/(1-C+P) from opposite-fold coin premiums",
            "crossfit_iv": "median of opposite-fold event-median implied forwards; at least two events",
            "constrained_size_recovery_passes": recovery_passed,
            "recovery_verification_error": recovery_error,
            "dependent_variable": design["dependent_variable"],
        }
        if historical_run:
            record.update(sample_design=config["historical"]["design"], archive_status=archive_record["run_status"],
                          archive_coverage=archive_record["archive_coverage"], simulation_validation=KNOWN_SIMULATION_DESIGN)
        with TemporaryDirectory(prefix=".forward-sensitivity-", dir=out) as stage_dir:
            stage = Path(stage_dir)
            for name, table in tables.items():
                table.to_csv(stage / name, index=False)
            if any(sha256(path) != digest for path, digest in input_hashes.items()):
                raise ValueError("Forward sensitivity inputs changed during estimation")
            record["outputs"] = {name: sha256(stage / name) for name in tables}
            (stage / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            for name in (*tables, "manifest.json"):
                (stage / name).replace(out / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--analysis-dir", required=True, type=Path, help="run directory with simulations and forward_audit")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="normalized Deribit and FRED cache directory")
    parser.add_argument("--simulations-dir", type=Path, help="known-design WP2 simulation results")
    parser.add_argument("--recovery-dir", type=Path, help="known-design constrained size-recovery results")
    parser.add_argument("--jobs", type=int, default=1, help="parallel bootstrap workers per panel")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", action="append", choices=[":".join(case) for case in CASES],
                      help="evaluate only this method:support, with one flag per case")
    mode.add_argument("--assemble-only", action="store_true", help="publish tables only if all eight checkpoints verify")
    parser.add_argument("--checkpoint-source", type=Path, action="append", default=[],
                        help="additional read-only .checkpoints directory from a worker server")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        cases = None if args.case is None else {tuple(case.split(":")) for case in args.case}
        run_market(args.config, args.analysis_dir.resolve(), args.out_dir.resolve(), jobs=args.jobs,
                   cache=args.cache, simulations=args.simulations_dir, recovery=args.recovery_dir,
                   cases=cases, checkpoint_sources=args.checkpoint_source, assemble_only=args.assemble_only)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Forward sensitivity: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
