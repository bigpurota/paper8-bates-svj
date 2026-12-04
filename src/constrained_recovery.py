"""Independent, synthetic-only validation of the preregistered SVJDC recovery gate."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import hashlib
import json
from math import ceil
import os
from pathlib import Path
from time import perf_counter

# Each worker fits a panel. Avoid nested BLAS pools before importing NumPy.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import scipy
from scipy.stats import binomtest
import yaml

from .estimate import _fit_prepared, _PreparedPanel
from .joint_fit import _JointObjective, _joint_svjdc, _lr
from .pricing import jump_variance
from .simulate import (
    _CALIBRATION_REPS, _Design, _get_design, _hash_panel, _rank_p, _simulate_panel, _WORLDS,
)
from .vol_timeseries import _loglik as _cir_loglik, fit_cir


ROOT = Path(__file__).resolve().parents[1]
METHOD = "Wednesday HAC sandwich, Bartlett lag 3, joint Hessian including daily states, estimate +/- 2 SE"
QUANTITIES = ("lambda", "delta", "jump_share")
TESTS = ("sv_vs_svjd", "svc_vs_svjdc")


@dataclass(frozen=True)
class Task:
    world: str
    replication: int
    seed: int
    design: _Design
    stream: str
    expected_input_sha256: str | None = None


def _jump_share(params):
    jump = jump_variance(params)
    return float(jump / (jump + params.alpha / params.beta))


def _measures(params):
    return np.array([params.lam, params.delta, _jump_share(params)])


def _weekly_joint_scores(objective, x):
    """Scores for the profiled variance QL, assigning a CIR transition to its end date."""
    prepared = objective.prepared
    variance = np.exp(x[objective.n_structural:])
    _, _, sse, err, vega = objective.components(x, derivative=True)
    fitted = prepared.raw_fitted(prepared.target + err / prepared.sqrt_weight)
    sq_resid = (fitted - prepared.panel.premium_over_forward)**2
    counts = np.bincount(prepared.row_day)
    scale_score = np.bincount(prepared.row_day, weights=sq_resid) / sse - counts / prepared.nquotes
    weighted_resid = err * prepared.sqrt_weight * prepared.nquotes / sse
    scores = np.zeros((prepared.ndays, len(x)))
    for i in range(len(objective.names)):
        high, low = objective.perturb(x, i, 1e-5)
        plus = prepared.surface(objective.option_params(high), variance, derivative=False)
        minus = prepared.surface(objective.option_params(low), variance, derivative=False)
        scores[:, i] = -prepared.by_day(weighted_resid * (plus - minus) / (high[i] - low[i]))
    day = np.arange(prepared.ndays)
    scores[day, objective.n_structural + day] = -prepared.by_day(weighted_resid * vega) * variance
    # Correct each score for the estimated common option residual variance.
    scores -= np.outer(scale_score, scores.sum(axis=0))

    def transitions(point):
        physical = np.exp(point[objective.cir_indices])
        path = np.exp(point[objective.n_structural:])
        return np.array([_cir_loglik(physical, path[i:i+1], path[i+1:i+2], objective.dt[i:i+1])
                         for i in range(len(objective.dt))])

    for i in objective.cir_indices:
        high, low = objective.perturb(x, i, 2e-5)
        scores[1:, i] += (transitions(high) - transitions(low)) / (high[i] - low[i])
    for i in range(prepared.ndays):
        # Only the two transitions touching V_i can depend on that state.
        previous, end = max(0, i - 1), min(prepared.ndays, i + 2)
        coord = objective.n_structural + i
        physical = np.exp(x[objective.cir_indices])
        step = 2e-5 * max(1., abs(x[coord]))
        for t in range(previous, end - 1):
            high, low = variance[t:t+2].copy(), variance[t:t+2].copy()
            high[i - t] *= np.exp(step)
            low[i - t] *= np.exp(-step)
            dt = objective.dt[t:t+1]
            scores[t+1, coord] += (_cir_loglik(physical, high[:1], high[1:], dt)
                                   - _cir_loglik(physical, low[:1], low[1:], dt)) / (2 * step)
    return scores


def _joint_standard_errors(prepared, dt, jump):
    """Delta method with nuisance state/parameter uncertainty and dependent Wednesdays."""
    if jump.at_bounds:
        return np.full(3, np.nan), "boundary"
    objective = _JointObjective(prepared, dt, "SVJDC")
    x = objective.encode(jump.params, jump.physical_params, jump.variance)
    hessian = np.empty((len(x), len(x)))
    jacobian = np.zeros((len(x), len(QUANTITIES)))
    for i in range(len(x)):
        high, low = objective.perturb(x, i, 1e-4)
        width = high[i] - low[i]
        _, plus = objective.value_and_score(high)
        _, minus = objective.value_and_score(low)
        hessian[:, i] = -(plus - minus) / width
        if i < len(objective.names):
            jacobian[i] = (_measures(objective.option_params(high)) - _measures(objective.option_params(low))) / width
    bread = (hessian + hessian.T) * .5
    eig = np.linalg.eigvalsh(bread)
    if not np.isfinite(eig).all() or eig[0] <= eig[-1] * 1e-10:
        return np.full(3, np.nan), "nonpositive_or_ill_conditioned_information"
    influence = _weekly_joint_scores(objective, x) @ np.linalg.solve(bread, jacobian)
    influence -= influence.mean(axis=0)
    # The Bartlett kernel is positive semidefinite. The lag was fixed at
    # the project's four-Wednesday block length minus one.
    variance = (influence**2).sum(axis=0)
    for lag in range(1, min(4, prepared.ndays)):
        variance += 2 * (1 - lag / 4) * (influence[lag:] * influence[:-lag]).sum(axis=0)
    if not np.all(np.isfinite(variance) & (variance > 0)):
        return np.full(3, np.nan), "invalid_sandwich_variance"
    return np.sqrt(variance * (prepared.ndays / (prepared.ndays - 1))), "available"


def _fit_task(task):
    started = perf_counter()
    panel, truth = _simulate_panel(task.world, task.design, np.random.default_rng(task.seed))
    checksum = _hash_panel(panel, truth)
    if task.expected_input_sha256 is not None and checksum != task.expected_input_sha256:
        raise ValueError(f"Archived input cannot be reproduced: {task.world}/{task.replication}")
    prepared = _PreparedPanel(panel)
    jd = _fit_prepared(prepared, "SVJD", None, False, 180)
    row = {"stream": task.stream, "world": task.world, "replication": task.replication,
           "seed": task.seed, "input_sha256": checksum, "n_days": prepared.ndays,
           "n_quotes": prepared.nquotes, "free_success": jd.success, "free_message": jd.message,
           "free_at_bounds": "|".join(jd.at_bounds), "free_nfev": jd.nfev,
           "free_sqrt_vjump": float(np.sqrt(jump_variance(jd.params))),
           **{f"free_{key}": float(value) for key, value in zip(QUANTITIES, _measures(jd.params))}}
    if task.stream != "original_replay":
        sv = _fit_prepared(prepared, "SV", None, False, 180)
        dt = np.diff(prepared.days).astype(int) / task.design.year_basis
        cir = fit_cir(sv.variance, dt, compute_se=False)
        objective = _JointObjective(prepared, dt, "SVC")
        svc = objective.fit([objective.encode(sv.params, (cir.alpha, cir.beta, cir.sigma_v), sv.variance)], 550)
        jump = _joint_svjdc(prepared, dt, svc, jd, 550)
        row.update(sv_success=sv.success, sv_message=sv.message, cir_success=cir.success, svc_success=svc.success,
                   svc_message=svc.message, svc_at_bounds="|".join(svc.at_bounds), svc_niter=svc.niter,
                   constrained_success=jump.success, constrained_message=jump.message,
                   constrained_at_bounds="|".join(jump.at_bounds), constrained_niter=jump.niter,
                   constrained_sqrt_vjump=jump.sqrt_jump_variance,
                   sv_vs_svjd_lr=float(_lr(sv, jd)), svc_vs_svjdc_lr=float(_lr(svc, jump)))
        for key, value in zip(QUANTITIES, _measures(jump.params)):
            row[f"constrained_{key}"] = float(value)
        if task.world == "J" and jump.success:
            try:
                errors, status = _joint_standard_errors(prepared, dt, jump)
            except (ArithmeticError, np.linalg.LinAlgError):
                errors, status = np.full(3, np.nan), "numerical_error"
            row["interval_status"] = status
            for key, estimate, error, actual in zip(QUANTITIES, _measures(jump.params), errors, _measures(_WORLDS["J"])):
                if np.isfinite(error):
                    low, high = estimate - 2 * error, estimate + 2 * error
                    row.update({f"{key}_se": float(error), f"{key}_ci_low": float(low),
                                f"{key}_ci_high": float(high), f"{key}_covered": bool(low <= actual <= high)})
    row["seconds"] = perf_counter() - started
    return row


def _sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _archive():
    archive_paths = [ROOT / "results" / folder / file
                     for folder in ("simulations_first_run", "simulations")
                     for file in ("panel_checks.csv", "panel_repetitions.csv")]
    archived_rows, checks, hashes = {}, [], {}
    for path in archive_paths:
        with path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        hashes[str(path.relative_to(ROOT))] = _sha256(path)
        if path.name == "panel_checks.csv":
            checks.extend({**r, "source": path.parent.name, "passed": r["passed"] == "True"}
                          for r in rows if r["world"] in ("SV", "BS") and r["check"] == "sqrt_jump_variance")
        else:
            for row in rows:
                if row["world"] in ("SV", "BS") and row["calibration"] == "False":
                    identity = (row["world"], int(row["replication"]), int(row["seed"]), row["input_sha256"])
                    archived_rows.setdefault(identity, []).append(path.parent.name)
    if len(checks) != 4 or any(check["passed"] for check in checks) or not archived_rows:
        raise ValueError("Missing archived failed free-SVJD diagnostics")
    return archived_rows, checks, hashes


def _tasks(design, rules, archived):
    roots = np.random.SeedSequence(rules["seed"]).spawn(3)
    streams = [("evaluation", "J", rules["j_repetitions"]), ("evaluation", "SV", rules["sv_repetitions"]),
               ("calibration", "SV", _CALIBRATION_REPS)]
    tasks = []
    for (stream, world, n), root in zip(streams, roots):
        tasks.extend(Task(world, i, int(seed.generate_state(1, dtype=np.uint64)[0]), design, stream)
                     for i, seed in enumerate(root.spawn(n), 1))
    evaluation_seeds = {t.seed for t in tasks}
    if len(evaluation_seeds) != len(tasks) or evaluation_seeds.intersection(seed for _, _, seed, _ in archived):
        raise ValueError("Simulation seeds must be distinct and independent of the archived draws")
    # Run calibration and J work early. Every stream is fixed before any fits.
    tasks[0:0] = tasks[-_CALIBRATION_REPS:]
    del tasks[-_CALIBRATION_REPS:]
    tasks.extend(Task(world, rep, seed, design, "original_replay", checksum)
                 for world, rep, seed, checksum in archived)
    return tasks


def _proportion(events, requested):
    resolved = [v for v in events if v is not None]
    n, k = len(resolved), sum(resolved)
    interval = binomtest(k, n).proportion_ci(method="exact") if n else None
    missing = requested - n
    # Bounds also cover both extreme assignments of every unresolved run.
    lower = binomtest(k, requested).proportion_ci(method="exact").low if requested else None
    upper = binomtest(k + missing, requested).proportion_ci(method="exact").high if requested else None
    return {"requested": requested, "n": n, "events": int(k), "rate": k / n if n else None,
            "ci_low": interval.low if interval else None, "ci_high": interval.high if interval else None,
            "ci_low_allow_missing": lower, "ci_high_allow_missing": upper}


def _calibrate(calibration, evaluation, alpha, minimum):
    reference = {}
    for test in TESTS:
        lrs = np.array([r[f"{test}_lr"] for r in calibration])
        valid = np.isfinite(lrs)
        enough = len(lrs) == _CALIBRATION_REPS and valid.sum() >= ceil(minimum * len(lrs))
        # An unresolved null statistic is counted against rejection.
        values = np.where(valid, lrs, np.inf)
        reference[test] = {"requested": _CALIBRATION_REPS, "converged": int(valid.sum()), "usable": bool(enough)}
        for row in evaluation:
            stat = row[f"{test}_lr"]
            p = float(_rank_p(stat, values)) if enough and np.isfinite(stat) else None
            row[f"{test}_p"] = p
            row[f"{test}_reject"] = p <= alpha if p is not None else None
    return reference


def _describe(values):
    values = np.array([x for x in values if x is not None and np.isfinite(x)])
    if not values.size:
        return {key: None for key in ("p05", "median", "p95")}
    return dict(zip(("p05", "median", "p95"), map(float, np.quantile(values, [.05, .5, .95]))))


def _size_gate(coverage, constrained_economic, convergence, rules):
    floor = rules["min_converged_fraction"]
    if not all(convergence[world]["constrained_success"]["rate"] is not None
               and convergence[world]["constrained_success"]["rate"] >= floor for world in ("SV", "J")):
        return "inconclusive", "insufficient_convergence"
    if (constrained_economic["n"] < ceil(floor * rules["sv_repetitions"])
            or any(stat["n"] < ceil(floor * rules["j_repetitions"]) for stat in coverage.values())):
        return "inconclusive", "insufficient_economic_or_interval_coverage"
    max_economic = rules["max_null_economic_exceedance_fraction"]
    min_coverage = rules["min_j_recovery_within_2se_fraction"]
    if constrained_economic["rate"] > max_economic or any(m["rate"] < min_coverage for m in coverage.values()):
        return "failed", "preregistered_observed_threshold_missed"
    if (constrained_economic["ci_high_allow_missing"] <= max_economic
            and all(m["ci_low_allow_missing"] >= min_coverage for m in coverage.values())):
        return "passes", "exact_intervals_support_preregistered_thresholds"
    return "inconclusive", "exact_intervals_cross_preregistered_thresholds"


def _summarize(rows, rules, alpha, checks):
    evaluation = [r for r in rows if r["stream"] == "evaluation"]
    calibration = [r for r in rows if r["stream"] == "calibration"]
    replay = [r for r in rows if r["stream"] == "original_replay"]
    worlds = {w: [r for r in evaluation if r["world"] == w] for w in ("SV", "J")}
    counts = {w: rules[f"{w.lower()}_repetitions"] for w in worlds}
    cutoff = rules["null_sqrt_vjump_diagnostic"]
    records = []

    def record(world, metric, values, n, **distribution):
        stat = {**_proportion(values, n), **distribution}
        records.append({"world": world, "metric": metric, **stat})
        return stat

    convergence = {w: {model: record(w, model, [r[model] for r in sample], counts[w])
                       for model in ("sv_success", "free_success", "cir_success", "svc_success", "constrained_success")}
                   for w, sample in worlds.items()}
    reference = _calibrate(calibration, evaluation, alpha, rules["min_converged_fraction"])
    size, power = ({test: record(w, test + "_reject", [r[f"{test}_reject"] for r in worlds[w]], counts[w])
                    for test in TESTS} for w in ("SV", "J"))
    coverage = {key: record("J", key + "_within_2se", [r.get(f"{key}_covered") for r in worlds["J"]], counts["J"],
                            truth=float(truth), **_describe([r[f"constrained_{key}"] for r in worlds["J"]
                                                           if r["constrained_success"]]))
                for key, truth in zip(QUANTITIES, _measures(_WORLDS["J"]))}
    paired = [r for r in worlds["SV"] if r["free_success"] and r["constrained_success"]]
    economical = {}
    for model in ("free", "constrained"):
        values = [r[f"{model}_sqrt_vjump"] > cutoff for r in worlds["SV"] if r[f"{model}_success"]]
        economical[model] = record("SV", f"{model}_economic_exceedance", values, counts["SV"])
        economical[f"{model}_paired"] = record("SV", f"{model}_economic_exceedance_paired",
                                               [r[f"{model}_sqrt_vjump"] > cutoff for r in paired], counts["SV"],
                                               **_describe([r[f"{model}_jump_share"] for r in paired]))
    for a, b in ((False, False), (False, True), (True, False), (True, True)):
        label = f"paired_free_{int(a)}_constrained_{int(b)}"
        economical[label] = record("SV", label,
                                  [(r["free_sqrt_vjump"] > cutoff) == a
                                   and (r["constrained_sqrt_vjump"] > cutoff) == b for r in paired], counts["SV"])
    original = {}
    for w in ("SV", "BS"):
        sample = [r for r in replay if r["world"] == w]
        original[w] = record(w, "archived_free_economic_exceedance_replay",
                             [r["free_sqrt_vjump"] > cutoff for r in sample if r["free_success"]], len(sample))
        original[w]["diagnostic_status"] = ("failed" if original[w]["n"] == len(sample) and original[w]["n"]
                                            and original[w]["rate"] > rules["max_null_economic_exceedance_fraction"]
                                            else "archive_failure_not_reproduced")
    status, reason = _size_gate(coverage, economical["constrained"], convergence, rules)
    speech = {"us.svjdc.size_identification_status": status}
    for prefix, stat in [("size." + key, s) for key, s in size.items()] + [("power." + key, s) for key, s in power.items()] + [
        ("coverage." + key, s) for key, s in coverage.items()
    ] + [("economic." + key, economical[key]) for key in ("free_paired", "constrained_paired")]:
        for field in ("n", "events", "rate", "ci_low", "ci_high", "truth", "p05", "median", "p95"):
            if stat.get(field) is not None:
                speech[f"us.svjdc.{prefix}.{field}"] = stat[field]
    return {"constrained_size_recovery_passes": status == "passes", "size_identification_status": status,
            "status_reason": reason, "coverage": coverage, "size": size, "power": power,
            "calibration": reference, "convergence": convergence, "sv_economic_exceedance": economical,
            "original_free_diagnostic_replay": original, "archived_free_diagnostics": checks,
            "speech_values": speech}, records


def _frequency_size(rows):
    """Plot-ready paired observations and reference-relative mark classifications."""
    reference = _WORLDS["J"]
    for row in rows:
        if row["stream"] != "evaluation" or row["world"] != "SV":
            continue
        for model in ("free", "constrained"):
            lam, delta, share = (row[f"{model}_{k}"] for k in QUANTITIES)
            success = row[f"{model}_success"]
            if not success or lam == 0:
                regime = "fit_failed" if not success else "zero_intensity_marks_unidentified"
            elif lam < reference.lam and delta >= reference.delta:
                regime = "rarer_at_least_as_large_as_J"
            elif lam >= reference.lam and delta < reference.delta:
                regime = "at_least_as_frequent_smaller_than_J"
            else:
                regime = "other"
            yield {"replication": row["replication"], "model": model, "success": success,
                   "lambda": lam, "delta": delta, "jump_share": share, "sqrt_vjump": row[f"{model}_sqrt_vjump"],
                   "bounds": row[f"{model}_at_bounds"], "regime": regime}


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path, obj):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run(config_path, out, jobs):
    started = perf_counter()
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    reporting = config["reporting"]
    rules = reporting["simulation_size_check"]
    if (rules["sv_repetitions"] < 100 or rules["j_repetitions"] < 20
            or rules["seed"] == config["seed"] or set(rules["size_quantity"]) != set(QUANTITIES)
            or rules["interval"] != "exact_clopper_pearson_95"):
        raise ValueError("Config must retain the independent preregistered design and its exact intervals")
    alpha = reporting["jump_test_alpha"]
    archived, checks, archive_hashes = _archive()
    original_config = ROOT / reporting["original_config"]
    code_hashes = {f"src/{name}.py": _sha256(ROOT / "src" / f"{name}.py") for name in (
        "constrained_recovery", "estimate", "joint_fit", "pricing", "simulate", "vol_timeseries",
    )}
    out.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(_get_design(config), rules, archived)
    rows = []
    if jobs == 1:
        for task in tasks:
            rows.append(_fit_task(task))
            if len(rows) % 10 == 0:
                print(f"Fitted {len(rows)}/{len(tasks)} synthetic panels", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_fit_task, task) for task in tasks}
            for future in as_completed(futures):
                rows.append(future.result())
                if len(rows) % 10 == 0:
                    print(f"Fitted {len(rows)}/{len(tasks)} synthetic panels", flush=True)
    rows.sort(key=lambda r: (r["stream"], r["world"], r["replication"], r["seed"]))
    if any(_sha256(ROOT / name) != checksum for name, checksum in (code_hashes | archive_hashes).items()):
        raise RuntimeError("An input file changed while the recovery experiment was running")
    if any(sha in {r["input_sha256"] for r in rows if r["stream"] == "original_replay"}
           for sha in [r["input_sha256"] for r in rows if r["stream"] == "evaluation"]):
        raise ValueError("An evaluation panel duplicates an archived input")
    identification, summary = _summarize(rows, rules, alpha, checks)
    _write_csv(out / "replications.csv", rows)
    _write_csv(out / "summary.csv", summary)
    _write_csv(out / "frequency_size.csv", list(_frequency_size(rows)))
    _write_csv(out / "speech_values.csv", [{"key": key, "value": format(v, ".4g") if isinstance(v, float) else v,
                                          "raw": v} for key, v in identification["speech_values"].items()])
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    input_hash = hashlib.sha256("".join(r["input_sha256"] for r in rows).encode("ascii")).hexdigest()
    provenance = {
        "run_id": f"constrained-recovery-{rules['seed']}-{config_hash[:10]}",
        "config_sha256": config_hash, "code_sha256": code_hashes, "input_sha256": input_hash,
        "input_digest_rule": "SHA256 of concatenated lowercase panel SHA256 hex strings in replications.csv order",
        "input_kind": "generated, no market data", "archived_input_files_sha256": archive_hashes,
        "original_config_sha256": _sha256(original_config),
        "seed": rules["seed"], "rules": rules, "jump_test_alpha": alpha, "jobs": jobs,
        "numpy": np.__version__, "scipy": scipy.__version__, "elapsed_seconds": perf_counter() - started,
        "coverage_interval_method": METHOD,
        "rate_interval_method": "two-sided exact 95% Clopper-Pearson, conditional on resolved fits; additional extreme bounds allow unresolved outcomes",
        "calibration_method": "Independent SV panels with the same grouped AR noise as evaluation. Plus-one upper-tail ranks. Size/power intervals condition on this shared reference. The BTC fitted-null bootstrap is a separate procedure.",
        "frequency_size_rule": "Descriptive regimes relative to the synthetic J truth, lambda=0.55/year and delta=0.38, without implying a profile-likelihood ridge.",
        "sv_delta_interpretation": "No true mark distribution when lambda is zero; delta is descriptive only in SV.",
        "truth": {w: dict(zip(QUANTITIES, map(float, _measures(_WORLDS[w])))) for w in ("SV", "J")},
        "output_sha256": {name: _sha256(out / name) for name in (
            "replications.csv", "summary.csv", "frequency_size.csv", "speech_values.csv",
        )},
    }
    identification.update(provenance)
    _write_json(out / "identification.json", identification)
    _write_json(out / "run_manifest.json", {**provenance, "output_sha256": {
        **provenance["output_sha256"], "identification.json": _sha256(out / "identification.json"),
    }})
    print(f"SVJDC size identification: {identification['size_identification_status']} ({out})", flush=True)
    return identification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    _run(args.config, args.out_dir, args.jobs)


if __name__ == "__main__":
    main()
