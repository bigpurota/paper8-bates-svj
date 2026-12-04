"""Synthetic panel diagnostics and CIR recovery for the Bates replication."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import Bounds, brentq, minimize
from scipy.special import ive
from scipy.stats import binomtest, chi2
import yaml

from .estimate import (
    OptionPanel, _PreparedPanel, _VARIANCE_BOUNDS, _decode, _encode, _fit_prepared,
    _gaussian_loglik, _parameter_bounds, _structural_derivatives,
)
from .pricing import BatesParams, jump_variance, price
from .vol_timeseries import cir_loglik, fit_cir, simulate_cir


# Synthetic fallback of §4.6, fixed before running either panel or CIR fits.
_MATURITY_DAYS = (35, 120)
_STRIKE_POSITIONS = np.r_[np.arange(-19, 0, 2), np.arange(1, 20, 2)] * .12
_TRADES_PER_STRIKE_SIDE = 5
_RATE = .04
_ATM_VOL = .60
_GROUP_PERSISTENCE = .45
_COMMON_GROUP_INNOVATION = .15
_GROUP_VARIANCE_FRACTION = .50
_CIR_LENGTHS = (104, 300, 372)
_CIR_PARAMS = (.36, 1.50, .57)  # physical: alpha, beta, sigma_v
_SV_PARAMS = BatesParams(.36, 1.15, .57, -.25)
_J_PARAMS = BatesParams(.36, 1.15, .57, -.25, .55, -.020, .38)
_WORLDS = {"J": _J_PARAMS, "SV": _SV_PARAMS, "BS": BatesParams()}
_CALIBRATION_REPS = 39
_JUMP_RELEVANCE = .03  # sqrt(annualized jump variation), in vol units
_SMILE_RELEVANCE = .01  # wing-minus-center implied vol, in vol units
_SIGNIFICANCE = .05


@dataclass(frozen=True)
class _Design:
    days: tuple[str, ...]
    year_basis: int
    edges: tuple[float, ...]
    tick: float


def _get_design(config):
    sample = config["sample"]
    start = np.datetime64(sample["start_date"], "D")
    end = np.datetime64(sample["end_date"], "D")
    days = np.arange(start, end + np.timedelta64(1, "D"), dtype="datetime64[D]")
    weekdays = ("Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday")
    days = days[days.astype(int) % 7 == weekdays.index(sample["weekday"])]
    if len(days) < 5:
        raise ValueError("simulated panel requires at least five trading dates")
    return _Design(tuple(days.astype(str)), sample["year_basis_days"],
                   tuple(sample["moneyness"]["bin_edges"]), sample["filters"]["tick_underlying"])


def _simulate_panel(world, design, rng):
    days = np.array(design.days, dtype="datetime64[D]")
    dt = np.diff(days).astype(int) / design.year_basis
    if world == "BS":
        variance = np.full(len(days), _ATM_VOL**2)
    else:
        alpha, beta, sigma = _CIR_PARAMS
        v0 = rng.gamma(2 * alpha / sigma**2, sigma**2 / (2 * beta))
        variance = simulate_cir(_CIR_PARAMS, v0, dt, rng)
    maturities = np.array(_MATURITY_DAYS) / design.year_basis
    maturity, is_call, moneyness = (col.ravel() for col in np.meshgrid(
        maturities, (False, True), _STRIKE_POSITIONS, indexing="ij",
    ))
    strike = np.exp(moneyness * _ATM_VOL * np.sqrt(maturity))
    bucket = np.searchsorted(design.edges, moneyness, side="right")
    group_cols = np.column_stack((maturity, is_call, bucket))
    groups, group = np.unique(group_cols, axis=0, return_inverse=True)
    group_td = np.linspace(4.7, 16., len(design.edges) + 1)
    # The bins are ordered from low to high strike. Larger residual dispersion
    # is assigned toward the wings on both sides, using the Table 3 SD range.
    distance = np.abs(groups[:, 2].astype(int) - len(design.edges) / 2)
    sd = design.tick * group_td[np.rint(2 * distance).astype(int)]
    iid, common = rng.normal(size=(len(days), len(groups))), rng.normal(size=(len(days), 1))
    shocks = np.sqrt(1 - _COMMON_GROUP_INNOVATION) * iid + np.sqrt(_COMMON_GROUP_INNOVATION) * common
    for i in range(1, len(days)):
        persistence = _GROUP_PERSISTENCE ** (dt[i - 1] * design.year_basis / 7)
        shocks[i] = persistence * shocks[i - 1] + np.sqrt(1 - persistence**2) * shocks[i]
    points = np.repeat(np.arange(len(strike)), _TRADES_PER_STRIKE_SIDE)
    clean = price(1., strike[None, :], maturity[None, :], _RATE, variance[:, None],
                  _WORLDS[world], is_call[None, :])
    premium = clean[:, points] + sd[group[points]] * (
        np.sqrt(_GROUP_VARIANCE_FRACTION) * shocks[:, group[points]]
        + np.sqrt(1 - _GROUP_VARIANCE_FRACTION) * rng.normal(size=(len(days), len(points)))
    )
    return OptionPanel(
        np.repeat(days, len(points)), np.tile(maturity[points], len(days)),
        np.tile(strike[points], len(days)), np.full(premium.size, _RATE),
        np.tile(is_call[points], len(days)), premium.ravel(),
    ), variance


def _cir_state_score(params, variance, dt):
    """Derivative of conditional log-density in log V, including Jacobian."""
    alpha, beta, sigma = params
    decay = np.exp(-beta * dt)
    scale = sigma**2 * -np.expm1(-beta * dt) / (4 * beta)
    q = 2 * alpha / sigma**2 - 1
    y, nc = variance[1:] / scale, decay * variance[:-1] / scale
    root = np.sqrt(y * nc)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        ratio = ive(q + 1, root) / ive(q, root)
    correction = root * ratio
    score = np.r_[.5 * (correction - nc), 0.]
    score[1:] += 1 + q + .5 * (correction - y)
    return score


@dataclass(frozen=True)
class _JointFit:
    loglik: float
    success: bool
    x: np.ndarray
    niter: int
    message: str


def _joint_sv(prepared, option_fit, series_fit, dt, *, constrained, other=None):
    """Optimize the common variance path and both likelihood contributions.

    Option errors use the concentrated iid Gaussian quasi-likelihood. In SVC,
    options and CIR share alpha and sigma_v; beta under P is still separate.
    """
    names = ("alpha", "beta", "sigma_v", "rho")
    option_start = _encode([getattr(option_fit.params, name) for name in names], names)
    series_values = np.log([series_fit.alpha, series_fit.beta, series_fit.sigma_v])
    lo, hi = _parameter_bounds(names)
    lower, upper = [*lo, np.log(.001)], [*hi, np.log(100.)]
    initial = np.r_[option_start, series_values[1]]
    if not constrained:
        initial = np.r_[initial, series_values[[0, 2]]]
        lower.extend(np.log([1e-5, .005]))
        upper.extend(np.log([24., 4.]))
    lower = np.r_[lower, np.full(prepared.ndays, np.log(_VARIANCE_BOUNDS[0]))]
    upper = np.r_[upper, np.full(prepared.ndays, np.log(_VARIANCE_BOUNDS[1]))]
    initial = np.r_[initial, np.log(option_fit.variance)]
    if other is not None:
        # The unrestricted fit has the constrained fit as an admissible start.
        initial = np.r_[other.x[:5], other.x[[0, 2]], other.x[5:]]
    initial = np.clip(initial, lower, upper)
    structural_count = 5 if constrained else 7

    def series_params(x):
        log_params = x[[0, 4, 2]] if constrained else x[[5, 4, 6]]
        return np.exp(log_params)

    # Rescale structural coordinates and the daily log variances to reduce
    # the disparity between their likelihood curvatures.
    normalization = prepared.ndays
    structural_step = np.array([.15, .15, .12, .10, .45, .45, .25])[:structural_count]
    coordinate_scale = np.r_[structural_step, np.full(prepared.ndays, .025)]

    def loss(z):
        x = initial + coordinate_scale * z
        theta = x[:4]
        params = _decode(theta, names)
        variance = np.exp(x[structural_count:])
        cir = series_params(x)
        ll = cir_loglik(cir, variance, dt)
        if not np.isfinite(ll):
            return 1e10 + np.dot(z, z), 2 * z
        price_fit, dv = prepared.surface(params, variance)
        error = (price_fit - prepared.target) * prepared.sqrt_weight
        sse = error @ error + prepared.within_sse
        value = _gaussian_loglik(sse, prepared.nquotes) + ll
        multiplier = prepared.nquotes / sse
        v_score = -multiplier * prepared.by_day(error * prepared.sqrt_weight * dv) * variance
        grad = np.zeros_like(x)
        grad[structural_count:] = v_score + _cir_state_score(cir, variance, dt)
        derivatives = _structural_derivatives(prepared, theta, names, variance)
        grad[:4] = -multiplier * ((error * prepared.sqrt_weight) @ derivatives)
        cir_slots = (0, 4, 2) if constrained else (5, 4, 6)
        for slot in cir_slots:
            h = 2e-5
            shifted = x.copy()
            shifted[slot] += h
            plus = cir_loglik(series_params(shifted), variance, dt)
            shifted[slot] -= 2 * h
            minus = cir_loglik(series_params(shifted), variance, dt)
            grad[slot] += (plus - minus) / (2 * h)
        if not np.isfinite(grad).all():
            return 1e10 + np.dot(z, z), 2 * z
        return -value / normalization, -grad * coordinate_scale / normalization

    opt = minimize(loss, np.zeros_like(initial), method="L-BFGS-B", jac=True,
                   bounds=Bounds((lower - initial) / coordinate_scale, (upper - initial) / coordinate_scale),
                   options={"maxiter": 550, "ftol": 5e-10, "gtol": 5e-5, "maxls": 30, "maxcor": 24})
    x = initial + coordinate_scale * opt.x
    return _JointFit(float(-opt.fun * normalization), bool(opt.success), x, opt.nit, str(opt.message))


def _implied_smile(params, variance, year_basis):
    time = _MATURITY_DAYS[0] / year_basis
    distances = np.array([-1.6, -.15, .15, 1.6])
    strike = np.exp(distances * _ATM_VOL * np.sqrt(time))
    call = strike >= 1
    quote = price(1., strike, time, 0., variance, params, call)
    bs = BatesParams()
    iv = np.array([brentq(lambda vol: price(1., k, time, 0., vol**2, bs, c) - p, .0001, 10.)
                   for k, c, p in zip(strike, call, quote)])
    return float((iv[0] + iv[3] - iv[1] - iv[2]) / 2)


def _hash_panel(panel, variance):
    digest = hashlib.sha256()
    for value in (panel.day, panel.maturity, panel.strike_over_forward, panel.rate,
                  panel.is_call, panel.premium_over_forward, variance):
        digest.update(value.tobytes())
    return digest.hexdigest()


def _panel_replication(task):
    world, replication, calibration, seed, design = task
    started = perf_counter()
    panel, truth = _simulate_panel(world, design, np.random.default_rng(seed))
    prepared = _PreparedPanel(panel)
    sv = _fit_prepared(prepared, "SV", None, False, 180)
    jd = _fit_prepared(prepared, "SVJD", None, not calibration, 180)
    jump_lr = max(0., 2 * (jd.loglik - sv.loglik))
    row = {
        "world": world, "replication": replication, "calibration": calibration, "seed": seed,
        "n_days": prepared.ndays, "n_quotes": prepared.nquotes, "input_sha256": _hash_panel(panel, truth),
        "sv_success": sv.success, "svjd_success": jd.success,
        "sv_bounds": "|".join(sv.at_bounds), "svjd_bounds": "|".join(jd.at_bounds),
        "sv_nfev": sv.nfev, "svjd_nfev": jd.nfev,
        "sigma_v_sv_options": sv.params.sigma_v, "sigma_v_sv_cir": np.nan, "sigma_v_sv_ratio": np.nan,
        "sv_state_rmse": float(np.sqrt(np.mean((truth - sv.variance)**2))),
        "svjd_state_rmse": float(np.sqrt(np.mean((truth - jd.variance)**2))),
        "lambda_svjd": jd.params.lam, "lambda_se": jd.se.get("lam", np.nan),
        "delta_svjd": jd.params.delta, "delta_se": jd.se.get("delta", np.nan),
        "lambda_within_2se": None, "delta_within_2se": None,
        "sqrt_jump_variance": float(np.sqrt(jump_variance(jd.params))),
        "jump_lr": jump_lr, "jump_empirical_p": np.nan,
        "svc_lr": np.nan, "svc_chi2_p": np.nan, "svc_empirical_p": np.nan,
        "cir_success": None, "svc_success": None, "sv_joint_success": None,
        "svc_niter": None, "sv_joint_niter": None,
        "svc_message": None, "sv_joint_message": None,
        "bs_extra_sse_reduction": np.nan, "smile_iv_svjd": np.nan, "smile_iv_sv": np.nan,
    }
    if world == "J":
        for stat, attr in (("lambda", "lam"), ("delta", "delta")):
            error = row[f"{stat}_se"]
            if np.isfinite(error):
                row[f"{stat}_within_2se"] = bool(abs(row[f"{stat}_svjd"] - getattr(_J_PARAMS, attr)) <= 2 * error)
    if world == "BS":
        bs = _fit_prepared(prepared, "BS", None, False, 1)
        row["bs_extra_sse_reduction"] = 1 - jd.sse / bs.sse
        row["smile_iv_svjd"] = _implied_smile(jd.params, np.median(jd.variance), design.year_basis)
        row["smile_iv_sv"] = _implied_smile(sv.params, np.median(sv.variance), design.year_basis)
    else:
        dt = np.diff(panel.day.reshape(prepared.ndays, -1)[:, 0]).astype(int) / design.year_basis
        cir = fit_cir(sv.variance, dt, compute_se=False)
        svc = _joint_sv(prepared, sv, cir, dt, constrained=True)
        free = _joint_sv(prepared, sv, cir, dt, constrained=False, other=svc)
        if free.loglik + 1e-4 < sv.loglik + cir.loglik:
            alternative = _joint_sv(prepared, sv, cir, dt, constrained=False)
            free = max((free, alternative), key=lambda candidate: candidate.loglik)
        row.update(
            sigma_v_sv_cir=cir.sigma_v, sigma_v_sv_ratio=sv.params.sigma_v / cir.sigma_v,
            cir_success=cir.success, svc_success=svc.success, sv_joint_success=free.success,
            svc_niter=svc.niter, sv_joint_niter=free.niter, svc_message=svc.message, sv_joint_message=free.message,
            svc_lr=max(0., 2 * (free.loglik - svc.loglik)),
        )
        row["svc_chi2_p"] = float(chi2.sf(row["svc_lr"], 2))
    row["seconds"] = perf_counter() - started
    return row


def _cir_replication(task):
    n, replication, seed, year_basis = task
    rng = np.random.default_rng(seed)
    alpha, beta, sigma = _CIR_PARAMS
    v0 = rng.gamma(2 * alpha / sigma**2, sigma**2 / (2 * beta))
    dt = np.full(n - 1, 7 / year_basis)
    values = simulate_cir(_CIR_PARAMS, v0, dt, rng)
    fit = fit_cir(values, dt, compute_se=False)
    return {"n": n, "replication": replication, "seed": seed, "alpha": fit.alpha, "beta": fit.beta,
            "sigma_v": fit.sigma_v, "success": fit.success, "loglik": fit.loglik,
            "input_sha256": hashlib.sha256(values.tobytes()).hexdigest()}


def _rank_p(value, calibration):
    return (1 + np.count_nonzero(np.asarray(calibration) >= value)) / (len(calibration) + 1)


def _rejection_summary(row, name, values):
    valid = [item for item in values if item is not None]
    total, events = len(valid), sum(valid)
    row[f"{name}_tested"] = total
    row[f"{name}_events"] = events
    row[f"{name}_rate"] = events / total if total else np.nan
    interval = binomtest(events, total).proportion_ci() if total else None
    row[f"{name}_lo_95"] = interval.low if interval else np.nan
    row[f"{name}_hi_95"] = interval.high if interval else np.nan


def _mean(values):
    keep = [value for value in values if np.isfinite(value)]
    return float(np.mean(keep)) if keep else np.nan


def _panel_summary(rows):
    calibration = [row for row in rows if row["calibration"]]
    # Keep every draw in the rank reference so that filtering on a solver
    # status cannot silently bias the calibration. Export the statuses.
    if calibration:
        for row in rows:
            if not row["calibration"] and row["world"] != "BS":
                for name in ("svc", "jump"):
                    if np.isfinite(row[f"{name}_lr"]):
                        row[f"{name}_empirical_p"] = _rank_p(
                            row[f"{name}_lr"], [ref[f"{name}_lr"] for ref in calibration],
                        )
    result = []
    for world, params in _WORLDS.items():
        draws = [row for row in rows if row["world"] == world and not row["calibration"]]
        summary = {"world": world, "repetitions": len(draws), "calibration_repetitions": len(calibration),
                   "n_days": draws[0]["n_days"], "n_quotes": draws[0]["n_quotes"],
                   "true_alpha": params.alpha, "true_beta_q": params.beta, "true_sigma_v": params.sigma_v,
                   "true_lambda": params.lam, "true_delta": params.delta,
                   "true_sqrt_jump_variance": np.sqrt(jump_variance(params)),
                   "mean_sqrt_jump_variance": _mean(row["sqrt_jump_variance"] for row in draws),
                   "mean_smile_iv_svjd": _mean(row["smile_iv_svjd"] for row in draws),
                   "mean_smile_iv_sv": _mean(row["smile_iv_sv"] for row in draws),
                   "mean_bs_extra_sse_reduction": _mean(row["bs_extra_sse_reduction"] for row in draws),
                   "mean_sv_sigma_v_ratio": _mean(row["sigma_v_sv_ratio"] for row in draws),
                   "mean_lambda_svjd": _mean(row["lambda_svjd"] for row in draws),
                   "mean_delta_svjd": _mean(row["delta_svjd"] for row in draws),
                   "median_lambda_svjd": float(np.median([row["lambda_svjd"] for row in draws])),
                   "median_delta_svjd": float(np.median([row["delta_svjd"] for row in draws])),
                   "seconds_total": sum(row["seconds"] for row in draws)}
        for name in ("sv_success", "svjd_success", "cir_success", "svc_success", "sv_joint_success",
                     "lambda_within_2se", "delta_within_2se"):
            _rejection_summary(summary, name, [row[name] for row in draws])
        for name, threshold in (("svc_chi2_p", .05), ("svc_empirical_p", .05), ("jump_empirical_p", .05),
                                ("sqrt_jump_variance", _JUMP_RELEVANCE), ("smile_iv_svjd", _SMILE_RELEVANCE),
                                ("smile_iv_sv", _SMILE_RELEVANCE),
                                ("sigma_v_sv_ratio", 1.)):
            values = [row[name] for row in draws if np.isfinite(row[name])]
            events = [value <= threshold if name.endswith("_p") else abs(value) > threshold for value in values]
            _rejection_summary(summary, name, events)
        result.append(summary)
    return result


def _panel_checks(summary):
    checks = []

    def add(row, check, passed, tested, value, rule):
        checks.append({"world": row["world"], "check": check, "passed": bool(passed),
                       "repetitions": row["repetitions"], "valid_repetitions": tested,
                       "value": value, "rule": rule})

    for row in summary:
        n = row["repetitions"]
        world = row["world"]
        for fit_name in ("sv_success", "svjd_success", "cir_success", "svc_success", "sv_joint_success"):
            tested, rate = row[f"{fit_name}_tested"], row[f"{fit_name}_rate"]
            if tested:
                add(row, fit_name, tested == n and rate >= .95, tested, rate, "at least 95% converged")
        if world == "J":
            for name in ("sigma_v_sv_ratio", "svc_empirical_p", "jump_empirical_p",
                         "lambda_within_2se", "delta_within_2se"):
                tested, rate = row[f"{name}_tested"], row[f"{name}_rate"]
                add(row, name, tested == n and rate > .5, tested, rate, "event in a majority of draws")
        if world == "SV":
            for name in ("svc_empirical_p", "jump_empirical_p"):
                tested, rate = row[f"{name}_tested"], row[f"{name}_rate"]
                lower, upper = row[f"{name}_lo_95"], row[f"{name}_hi_95"]
                add(row, name, tested == n and lower <= _SIGNIFICANCE <= upper,
                    tested, rate, "exact 95% binomial interval includes 5%")
        for name in ({"J": (), "SV": ("sqrt_jump_variance",),
                      "BS": ("sqrt_jump_variance", "smile_iv_svjd", "smile_iv_sv")}[world]):
            tested, rate = row[f"{name}_tested"], row[f"{name}_rate"]
            add(row, name, tested == n and rate <= .20, tested, rate, "economic exceedances in at most 20% of draws")
    return checks


def _cir_summary(rows):
    result = []
    for n in _CIR_LENGTHS:
        subset = [row for row in rows if row["n"] == n]
        successes = [row for row in subset if row["success"]]
        for name, truth in zip(("alpha", "beta", "sigma_v"), _CIR_PARAMS):
            values = np.array([row[name] for row in successes])
            mean = values.mean() if len(values) else np.nan
            result.append({"n": n, "parameter": name, "truth": truth, "repetitions": len(subset),
                           "successful_fits": len(successes), "mean": mean,
                           "median": np.median(values) if len(values) else np.nan, "bias": mean - truth,
                           "rmse": np.sqrt(np.mean((values - truth)**2)) if len(values) else np.nan,
                           "p05": np.quantile(values, .05) if len(values) else np.nan,
                           "p95": np.quantile(values, .95) if len(values) else np.nan})
    return result


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _seed_sequence(seed, arm, n):
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in np.random.SeedSequence([seed, arm]).spawn(n)]


def _run_replications(worker, tasks, jobs):
    if jobs == 1:
        yield from map(worker, tasks)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            yield from pool.map(worker, tasks)


def _code_hashes():
    return {f"src/{name}": hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("estimate.py", "pricing.py", "simulate.py", "vol_timeseries.py")}


def run(config_path, out_dir, *, jobs=1):
    """Run the configured held-out panels and exact CIR recovery experiment."""
    started = perf_counter()
    config_path, out_dir = Path(config_path), Path(out_dir)
    config_bytes = config_path.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    config = yaml.safe_load(config_bytes)
    code_hash = _code_hashes()
    design = _get_design(config)
    seed = int(config["seed"])
    panels = int(config["simulation"]["panel_repetitions"])
    time_series = int(config["simulation"]["time_series_repetitions"])
    calibration_reps = int(config["simulation"].get("panel_calibration_repetitions", _CALIBRATION_REPS))
    if min(jobs, panels, time_series, calibration_reps) < 1:
        raise ValueError("jobs and replication counts must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    cir_seeds = _seed_sequence(seed, 0, time_series * len(_CIR_LENGTHS))
    cir_tasks = [(n, i + 1, cir_seeds[group * time_series + i], design.year_basis)
                 for group, n in enumerate(_CIR_LENGTHS) for i in range(time_series)]
    cir_rows = list(_run_replications(_cir_replication, cir_tasks, jobs))
    _write_csv(out_dir / "cir_repetitions.csv", cir_rows)
    _write_csv(out_dir / "cir_summary.csv", _cir_summary(cir_rows))
    cir_seconds = perf_counter() - started
    print(f"CIR: {len(cir_rows)} replications in {cir_seconds:.1f} s", flush=True)

    seeds = _seed_sequence(seed, 1, 3 * panels + calibration_reps)
    tasks = [(world, i + 1, False, seeds[group * panels + i], design)
             for i in range(panels) for group, world in enumerate(_WORLDS)]
    tasks.extend(("SV", i + 1, True, seeds[3 * panels + i], design) for i in range(calibration_reps))
    rows = []
    for row in _run_replications(_panel_replication, tasks, jobs):
        rows.append(row)
        subset = "calibration" if row["calibration"] else "evaluation"
        print(f"{row['world']} {subset} {row['replication']}: {row['seconds']:.1f} s", flush=True)
    summary = _panel_summary(rows)
    _write_csv(out_dir / "panel_repetitions.csv", rows)
    _write_csv(out_dir / "panel_summary.csv", summary)
    checks = _panel_checks(summary)
    _write_csv(out_dir / "panel_checks.csv", checks)
    if _code_hashes() != code_hash or config_path.read_bytes() != config_bytes:
        raise RuntimeError("simulation source or config changed during the run")
    input_digest = hashlib.sha256("".join(row["input_sha256"] for row in [*cir_rows, *rows]).encode()).hexdigest()
    run_id = f"simulations-{seed}-{config_hash[:10]}"
    manifest = {
        "run_id": run_id, "seed": seed, "config_sha256": config_hash, "code_sha256": code_hash,
        "input_sha256": input_digest, "input_kind": "generated, no market data",
        "input_digest_rule": "SHA256 of concatenated hex digests, CIR CSV then panel CSV order",
        "numpy": np.__version__, "scipy": scipy.__version__, "jobs": jobs,
        "design": {"calendar": asdict(design), "quotes_per_day_maturity": 200,
                   "maturity_days": _MATURITY_DAYS, "strike_positions": _STRIKE_POSITIONS.tolist(),
                   "atm_vol_for_strikes": _ATM_VOL, "rate": _RATE, "truth": {k: asdict(v) for k, v in _WORLDS.items()},
                   "physical_cir": dict(zip(("alpha", "beta", "sigma_v"), _CIR_PARAMS)),
                   "price_noise": {"ar": _GROUP_PERSISTENCE, "sd_in_ticks": [4.7, 16.],
                                   "cross_group_innovation_correlation": _COMMON_GROUP_INNOVATION,
                                   "variance_fraction_group": _GROUP_VARIANCE_FRACTION},
                   "synthetic_trades": "balanced repeated strikes, additive Gaussian errors, no trade filtering",
                   "panel_repetitions_per_world": panels, "independent_sv_calibration_repetitions": calibration_reps,
                   "cir_repetitions_per_length": time_series, "cir_lengths": _CIR_LENGTHS,
                   "significance_level": _SIGNIFICANCE, "jump_relevance_vol_units": _JUMP_RELEVANCE,
                   "smile_relevance_vol_units": _SMILE_RELEVANCE},
        "tests": {"svc_nominal": "chi-square(2) reference for iid options quasi-LR, descriptive under AR noise",
                  "svc_empirical": "upper-tail rank against independent simulated SV Q/P and noise calibration",
                  "jump_empirical": "upper-tail rank for SVJD vs SV profile quasi-LR with unidentified jump sizes",
                  "bs": "economic smile and jump diagnostics",
                  "solver_status": "all finite panel statistics included and convergence flags reported"},
        "panel_checks_passed": all(row["passed"] for row in checks),
        "elapsed_seconds": {"cir": cir_seconds, "panel": perf_counter() - started - cir_seconds,
                            "total": perf_counter() - started},
    }
    temp_manifest = out_dir / ".run_manifest.tmp"
    temp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    temp_manifest.replace(out_dir / "run_manifest.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.config, args.out_dir, jobs=args.jobs)


if __name__ == "__main__":
    main()
