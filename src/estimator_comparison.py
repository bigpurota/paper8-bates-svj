"""U3: does the estimator change the conclusion? NL-OLS vs IV-weighted NL-OLS vs NL-GLS.

Fits SV and SVJD on the two-year control BTC panel with the three registered
estimators (config.yaml estimation.primary / alternatives), then the exact
CIR model on each option-implied variance path. See estimate_alternatives
for the losses and the noise model.

NL-OLS is not refitted by default: the published Table 2 parameters of the
analysis directory are re-profiled on the rebuilt panel and must reproduce the
published lnL within --ols-tolerance (else the CPU fit is rerun from them).
IV weights use Black vegas at the implied volatility of the NL-OLS SVJD fitted
premium (--vega-at reference) so that the weight of a trade does not depend on
its own pricing error; --vega-at own uses the observed premium instead.

Every (estimator, model) fit is checkpointed in <out>/fits/ with the identity
of panel, sources and options, so an interrupted run resumes. Fits run in
--workers processes: NL-OLS first, then the four alternative fits.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from .analysis_tables import half_life
from .estimate import _MODELS, _PreparedPanel
from .estimate_alternatives import (
    VEGA_FLOOR_FRACTION, AltFit, default_starts, fit_gls, fit_iv_weighted, ols_at, ols_fit,
)
from .fit_progress import read_checked, write_checked
from .pricing import BatesParams, jump_variance
from .vol_timeseries import fit_cir

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("analysis_panel.py", "analysis_tables.py", "estimate.py", "estimate_alternatives.py",
           "estimator_comparison.py", "pricing.py", "r7_calibration.py", "run_analysis.py", "vol_timeseries.py")
DEFAULT_ANALYSIS = Path("results/cuda-btc-comparison-20261204")
OBJECTIVE = {
    "ols": "sum of squared premium/F residuals",
    "iv_weighted": "sum of (premium/F residual / Black vega)^2, approx. implied-vol SSE",
    "gls": "whitened quadratic form e' Cov(e)^-1 e under the fitted group AR(1) noise model",
}
LOGLIK = {
    "ols": "iid Gaussian, ML variance",
    "iv_weighted": "Gaussian with Var(e_i) = s^2 vega_i^2, ML s^2",
    "gls": "exact Gaussian density of e under eq. (23) noise with plug-in noise parameters",
}


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _params_dict(params):
    return {name: float(getattr(params, name)) for name in ("alpha", "beta", "sigma_v", "rho", "lam", "kbar", "delta")}


def _record(fit, seconds):
    return _plain(dict(estimator=fit.estimator, model=fit.model, params=_params_dict(fit.params), se=fit.se,
                       se_type=fit.se_type, days=[str(day) for day in fit.days.astype("datetime64[D]")],
                       variance=fit.variance, objective=fit.objective, loglik=fit.loglik,
                       sse=float(fit.residuals @ fit.residuals), n_trades=len(fit.residuals),
                       success=fit.success, message=fit.message, nfev=fit.nfev, at_bounds=list(fit.at_bounds),
                       extra=fit.extra, seconds=seconds))


def _ols_task(task):
    model, panel, published, options = task
    started = perf_counter()
    prepared = _PreparedPanel(panel)
    if published is not None:
        params, lnl, se = published
        fit = ols_at(prepared, model, params, se=se, message="published Table 2 parameters, variances re-profiled")
        gap = fit.loglik - lnl
        extra = dict(source="published_table2", published_lnL=lnl, lnL_gap=gap)
        if abs(gap) <= options["ols_tolerance"]:
            return _record(AltFit(**{**fit.__dict__, "extra": extra}), perf_counter() - started)
        refit = ols_fit(panel, model, start=params, max_nfev=options["max_nfev"])
        extra = dict(source="cpu_refit_from_published", published_lnL=lnl, lnL_gap_before_refit=gap,
                     lnL_gap=refit.loglik - lnl)
        return _record(AltFit(**{**refit.__dict__, "extra": extra}), perf_counter() - started)
    fit = ols_fit(panel, model, max_nfev=options["max_nfev"])
    return _record(AltFit(**{**fit.__dict__, "extra": dict(source="cpu_fit")}), perf_counter() - started)


def _restore_ols(prepared, record):
    return ols_at(prepared, record["model"], BatesParams(**record["params"]))


def _alt_task(task):
    estimator, model, panel, group_id, ols_records, options = task
    started = perf_counter()
    prepared = _PreparedPanel(panel)
    ols = _restore_ols(prepared, ols_records[model])
    if estimator == "iv_weighted":
        reference = None
        if options["vega_at"] == "reference":
            reference = _restore_ols(prepared, ols_records[options["vega_reference_model"]]).fitted
        starts = [ols.params] if options["iv_starts"] == "warm" else default_starts(prepared, model, ols.params)
        fit = fit_iv_weighted(panel, model, reference_premium=reference, starts=starts,
                              max_nfev=options["max_nfev"], floor_fraction=options["vega_floor"])
        fit = AltFit(**{**fit.__dict__, "extra": fit.extra | dict(
            vega_reference=options["vega_reference_model"] if reference is not None else "observed")})
    elif estimator == "gls":
        starts = [ols.params] if options["gls_starts"] == "warm" else default_starts(prepared, model, ols.params)
        fit, _ = fit_gls(panel, group_id, model, ols=ols, starts=starts, iterations=options["gls_iterations"],
                         common_correlation=options["common_correlation"], max_nfev=options["max_nfev"],
                         prepared=prepared)
    else:
        raise ValueError(estimator)
    return _record(fit, perf_counter() - started)


def _cir(record, year_days):
    days = np.array(record["days"], dtype="datetime64[D]")
    values = np.asarray(record["variance"], dtype=float)
    if len(values) < 5 or not np.all(values > 0):
        return None
    try:
        result = fit_cir(values, np.diff(days).astype(int) / year_days)
    except ValueError:
        return None
    return result if result.success else None


def summary_rows(records, year_days):
    rows = []
    for (estimator, model), rec in sorted(records.items()):
        p = BatesParams(**rec["params"])
        names = _MODELS[model]
        row = dict(estimator=estimator, model=model, status="ok" if rec["success"] else "fit_failed",
                   message=rec["message"], nfev=rec["nfev"], seconds=rec["seconds"],
                   at_bounds=", ".join(rec["at_bounds"]), n_trades=rec["n_trades"], n_wednesdays=len(rec["days"]),
                   objective=rec["objective"], objective_definition=OBJECTIVE[estimator], lnL=rec["loglik"],
                   lnL_definition=LOGLIK[estimator], sse=rec["sse"], rmse=math.sqrt(rec["sse"] / rec["n_trades"]),
                   se_type=rec["se_type"])
        for name in ("alpha", "beta", "sigma_v", "rho", "lam", "kbar", "delta"):
            column = "beta_star" if name == "beta" else name
            row[column] = getattr(p, name) if name in names else None
            row[column + "_se"] = rec["se"].get(name) if name in names else None
        row.update(half_life_options_months=half_life(p.beta),
                   sqrt_long_run_variance_options=math.sqrt(p.alpha / p.beta) if p.beta > 0 else None)
        if "lam" in names:
            vjump = float(jump_variance(p))
            row.update(sqrt_vjump=math.sqrt(vjump), jump_share=vjump / (vjump + p.alpha / p.beta))
        cir = _cir(rec, year_days)
        if cir is not None:
            row.update(cir_alpha=cir.alpha, cir_beta=cir.beta, cir_sigma_v=cir.sigma_v, cir_sigma_v_se=cir.se["sigma_v"],
                       cir_lnL=cir.loglik, half_life_series_months=half_life(cir.beta),
                       sigma_v_ratio_options_over_series=p.sigma_v / cir.sigma_v)
        extra = rec.get("extra") or {}
        if estimator == "iv_weighted":
            row.update(rmse_iv_approx=extra.get("rmse_iv_approx"), vega_reference=extra.get("vega_reference"),
                       n_vega_floored=extra.get("vega", {}).get("n_vega_floored"),
                       n_iv_fallback=extra.get("vega", {}).get("n_iv_fallback"))
        if estimator == "gls":
            noise = extra.get("noise", {})
            row.update(gls_cells=extra.get("n_cells"), gls_common_correlation=noise.get("common_correlation"),
                       gls_median_ar1=noise.get("median_ar1"), gls_shock_share_median=noise.get("shock_share_median"),
                       gls_lnL_at_ols_estimate=(extra.get("history") or [{}])[-1].get("loglik_ols_estimate"))
        if estimator == "ols":
            row.update(ols_source=extra.get("source"), published_lnL=extra.get("published_lnL"),
                       lnL_gap_vs_published=extra.get("lnL_gap"))
        rows.append(row)
    table = pd.DataFrame(rows)
    lr = []
    for estimator in table["estimator"].unique() if len(table) else []:
        part = table[table["estimator"] == estimator].set_index("model")
        if {"SV", "SVJD"} <= set(part.index):
            lr.append(dict(estimator=estimator, statistic="2*(lnL_SVJD - lnL_SV)",
                           value=2 * (part.loc["SVJD", "lnL"] - part.loc["SV", "lnL"]),
                           note="descriptive; no p-value (needs the registered bootstrap null)"))
    return table, pd.DataFrame(lr)


def _checkpoint_path(out, estimator, model):
    return out / "fits" / f"{estimator}_{model}.json"


def _load_checkpoint(path, identity_sha):
    if not path.exists():
        return None
    record = read_checked(path)
    return record if record.get("identity_sha256") == identity_sha else None


def run_panel(panel, group_id, out, *, identity, published=None, estimators=("ols", "iv_weighted", "gls"),
              models=("SV", "SVJD"), workers=1, options=None, year_days=365, input_sha256=None, log=print):
    """Fit, checkpoint and summarize. `published` maps model -> (params, lnL, se)."""
    options = dict(max_nfev=150, ols_tolerance=.05, gls_iterations=1, common_correlation=True,
                   vega_at="reference", vega_reference_model="SVJD", vega_floor=VEGA_FLOOR_FRACTION,
                   iv_starts="all", gls_starts="warm") | (options or {})
    identity = dict(identity, options=options)
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (out / "fits").mkdir(parents=True, exist_ok=True)
    write_checked(out / "identity.json", dict(identity=identity, identity_sha256=identity_sha))
    records = {}
    ols_models = sorted(set(models) | ({options["vega_reference_model"]}
                                       if "iv_weighted" in estimators and options["vega_at"] == "reference" else set()))

    def execute(tasks, worker):
        pending = {}
        for key, task in tasks.items():
            found = _load_checkpoint(_checkpoint_path(out, *key), identity_sha)
            if found is not None:
                records[key] = found
                log(f"{key[0]} {key[1]}: checkpoint found")
            else:
                pending[key] = task
        if not pending:
            return
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(pending)))) as pool:
            futures = {pool.submit(worker, task): key for key, task in pending.items()}
            for future in as_completed(futures):
                key = futures[future]
                record = future.result() | dict(identity_sha256=identity_sha)
                write_checked(_checkpoint_path(out, *key), record)
                records[key] = record
                log(f"{key[0]} {key[1]}: lnL {record['loglik']:.3f}, success={record['success']}, "
                    f"{record['seconds']:.1f} s")

    execute({("ols", model): (model, panel, (published or {}).get(model), options) for model in ols_models}, _ols_task)
    ols_records = {model: records[("ols", model)] for model in ols_models}
    alt = {(estimator, model): (estimator, model, panel, np.asarray(group_id), ols_records, options)
           for estimator in estimators if estimator != "ols" for model in models}
    execute(alt, _alt_task)
    wanted = {(e, m): r for (e, m), r in records.items() if e in estimators and m in models}
    table, lr = summary_rows(wanted, year_days)
    table.to_csv(out / "estimator_comparison.csv", index=False)
    lr.to_csv(out / "lr_svjd_vs_sv.csv", index=False)
    paths = pd.DataFrame([dict(estimator=e, model=m, date=d, variance=v) for (e, m), r in sorted(wanted.items())
                          for d, v in zip(r["days"], r["variance"])])
    paths.to_csv(out / "variance_paths.csv", index=False)
    noise = [dict(model=m, **row) for (e, m), r in sorted(wanted.items()) if e == "gls"
             for row in r["extra"].get("noise_components", [])]
    pd.DataFrame(noise).to_csv(out / "gls_noise.csv", index=False)
    outputs = ["estimator_comparison.csv", "lr_svjd_vs_sv.csv", "variance_paths.csv", "gls_noise.csv", "identity.json",
               *(f"fits/{e}_{m}.json" for e, m in sorted(wanted))]
    manifest = dict(
        run="u3_estimator_comparison", completed_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        identity=identity, identity_sha256=identity_sha, input_sha256=input_sha256 or {},
        seconds_by_fit={f"{e}_{m}": r["seconds"] for (e, m), r in sorted(wanted.items())},
        complete=len(wanted) == len(estimators) * len(models),
        outputs={name: _sha256(out / name) for name in outputs},
    )
    (out / "manifest.json").write_text(json.dumps(_plain(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return table, lr


def _published(table2, models):
    result = {}
    for model in models:
        row = table2.loc[model]
        names = _MODELS[model]
        values = {name: float(row["beta_star" if name == "beta" else name]) for name in names}
        se = {name: float(row[("beta_star" if name == "beta" else name) + "_se_cluster"]) for name in names}
        result[model] = (BatesParams(**values), float(row["lnL"]), se)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--analysis-dir", type=Path, default=ROOT / DEFAULT_ANALYSIS)
    parser.add_argument("--out-dir", type=Path, help="default: <analysis-dir>/estimator_comparison")
    parser.add_argument("--estimators", default="ols,iv_weighted,gls")
    parser.add_argument("--models", default="SV,SVJD")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-nfev", type=int, default=150)
    parser.add_argument("--gls-iterations", type=int, default=1, help="1 = two-step feasible GLS")
    parser.add_argument("--diagonal-sigma", action="store_true", help="GLS without the common innovation correlation")
    parser.add_argument("--vega-at", choices=("reference", "own"), default="reference")
    parser.add_argument("--iv-starts", choices=("warm", "all"), default="all")
    parser.add_argument("--gls-starts", choices=("warm", "all"), default="warm")
    parser.add_argument("--refit-ols", action="store_true", help="CPU NL-OLS fit instead of the published parameters")
    parser.add_argument("--ols-tolerance", type=float, default=.05)
    args = parser.parse_args(argv)
    from .r7_calibration import _load
    from .btc_jump_inference import _panel_digest

    config_path, cache, analysis = args.config.resolve(), args.cache.resolve(), args.analysis_dir.resolve()
    out = (args.out_dir or analysis / "estimator_comparison").resolve()
    estimators = tuple(args.estimators.split(","))
    models = tuple(model.upper() for model in args.models.split(","))
    started = perf_counter()
    config, panel, frame, table2, checked = _load(config_path, cache, analysis)
    if len(frame) != int(table2.loc["SV", "n_trades"]) or len(np.unique(panel.day)) != int(table2.loc["SV", "n_wednesdays"]):
        raise SystemExit("The rebuilt panel differs in size from the published Table 2")
    print(f"panel: {len(frame):,} trades, {len(np.unique(panel.day))} Wednesdays ({perf_counter() - started:.0f} s)",
          flush=True)
    sources = {name: _sha256(ROOT / "src" / name) for name in SOURCES}
    inputs = dict(checked) | {str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path):
                              _sha256(config_path)}
    for name in ("table2.csv", "variance_paths.csv", "analysis_manifest.json"):
        inputs[f"results/{analysis.name}/{name}"] = _sha256(analysis / name)
    inputs |= {f"src/{name}": digest for name, digest in sources.items()}
    identity = dict(run_id=analysis.name, config_sha256=_sha256(config_path), panel_sha256=_panel_digest(panel, frame["group_id"]),
                    cache_sha256=checked, source_sha256=sources, table2_sha256=_sha256(analysis / "table2.csv"),
                    refit_ols=args.refit_ols)
    options = dict(max_nfev=args.max_nfev, ols_tolerance=args.ols_tolerance, gls_iterations=args.gls_iterations,
                   common_correlation=not args.diagonal_sigma, vega_at=args.vega_at, iv_starts=args.iv_starts,
                   gls_starts=args.gls_starts)
    published = None if args.refit_ols else _published(table2, sorted(set(models) | {"SVJD"}))
    table, lr = run_panel(panel, frame["group_id"].to_numpy(), out, identity=identity, published=published,
                          estimators=estimators, models=models, workers=args.workers, options=options,
                          year_days=config["sample"]["year_basis_days"], input_sha256=inputs,
                          log=lambda message: print(message, file=sys.stderr, flush=True))
    columns = ["estimator", "model", "status", "lnL", "objective", "sigma_v", "cir_sigma_v",
               "sigma_v_ratio_options_over_series", "half_life_options_months", "half_life_series_months",
               "lam", "delta", "kbar", "jump_share"]
    print(table.reindex(columns=columns).to_string(index=False))
    if len(lr):
        print(lr.to_string(index=False))


if __name__ == "__main__":
    main()
