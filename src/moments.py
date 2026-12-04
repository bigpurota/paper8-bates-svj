"""Finite-strike option-implied log-return moments on the historical BTC archive."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.interpolate import PchipInterpolator
from scipy.optimize import isotonic_regression
from scipy.special import roots_legendre
import yaml

from .analysis_panel import _COMBO_COLUMNS, _contract_mask, _rates, _TRADE_COLUMNS, _utc, _window_label
from .panel import black76, invert_black76
from .pricing import BatesParams, cumulants, price


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs/preregistration/wp5_u1.yaml"
CELL = ["date", "expiry"]
MOMENTS = ("variance", "skewness", "excess_kurtosis")
MODELS = ("SV", "SVJD")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_wp4(directory, config, cache):
    stamp = directory / "analysis_manifest.json"
    manifest = json.loads(stamp.read_bytes())
    files = [directory / name for name in ("paper_vs_us.csv", "table2.csv", "variance_paths.csv")]
    checksums = {path.name: sha(path) for path in files}
    if any(manifest["outputs"].get(name) != digest for name, digest in checksums.items()):
        raise ValueError("Verify the historical WP4 outputs before running U1")
    inputs = [config, cache / "deribit_trades.parquet", cache / "fred.parquet"]
    hashes = {path.name: sha(path) for path in inputs}
    for name, digest in hashes.items():
        matches = [v for k, v in manifest["input_sha256"].items() if Path(k).name == name]
        if matches != [digest]:
            raise ValueError(f"WP4 did not use this {name}")
    table = pd.read_csv(files[1]).set_index("model")
    paths = pd.read_csv(files[2], parse_dates=["date"])
    paths["date"] = _utc(paths["date"])
    models = {}
    for name in MODELS:
        row = table.loc[name]
        if row["status"] != "ok":
            raise ValueError(f"WP4 {name} fit did not converge")
        fields = {k: row[k] for k in ("alpha", "sigma_v", "rho")}
        if name == "SVJD":
            fields.update({k: row[k] for k in ("lam", "kbar", "delta")})
        variance = paths.loc[paths.model.eq(name)].set_index("date")["variance"]
        if not variance.index.is_unique or not (np.isfinite(variance) & variance.gt(0)).all():
            raise ValueError(f"WP4 {name} initial variances must be finite and positive on distinct days")
        models[name] = BatesParams(beta=row["beta_star"], **fields), variance
    return models, manifest["run_id"], {**hashes, **checksums, stamp.name: sha(stamp)}


def parity_basis(options, minimum_pairs, minimum_strikes):
    keys = [*CELL, "minute", "strike"]
    cash_quotes = options.assign(cash=options.price * options.index_price, minute=options.timestamp_utc.dt.floor("min"))
    grouped = cash_quotes.groupby(keys, observed=True)
    median_index = grouped.index_price.median()
    discounts = grouped.discount.median()
    side_price = cash_quotes.groupby([*keys, "option_type"], observed=True).cash.median().unstack()
    side_price = side_price.reindex(columns=["C", "P"])
    strike = side_price.index.get_level_values("strike")
    basis = (strike + (side_price.C - side_price.P) / discounts) / median_index
    valid = basis.loc[np.isfinite(basis) & basis.gt(0)].rename("basis").reset_index()
    stats = valid.groupby(CELL).agg(parity_basis=("basis", "median"), parity_pairs=("basis", "size"),
                                   parity_strikes=("strike", "nunique"))
    eligible = stats.parity_pairs.ge(minimum_pairs) & stats.parity_strikes.ge(minimum_strikes)
    stats.loc[~eligible, "parity_basis"] = np.nan
    return stats


def read_strips(cache, sample, design):
    source = cache / "deribit_trades.parquet"
    fields = _TRADE_COLUMNS - {"iv"}
    fields |= set(_COMBO_COLUMNS).intersection(pq.read_schema(source).names)
    label = _window_label(sample, "primary")
    filters = [("currency", "==", sample["primary_currency"]), ("window", "==", label),
               ("settlement", "==", design["sample"]["settlement"]), ("kind", "in", ["option", "future"])]
    rows = pd.read_parquet(source, columns=sorted(fields), filters=filters)
    for name in ("date", "expiry", "timestamp_utc"):
        rows[name] = _utc(rows[name])
    expiry_date = rows.expiry.dt.normalize()
    rows["date"] = rows.date.dt.normalize()
    rows["expiry"] = rows.expiry.mask(rows.expiry.eq(expiry_date), expiry_date + pd.Timedelta(hours=8))
    for name in ("price", "index_price", "strike"):
        rows[name] = pd.to_numeric(rows[name], errors="coerce")
    dates = pd.date_range(sample["start_date"], sample["end_date"], freq="D", tz="UTC", unit="ns")
    fred = pd.read_parquet(cache / "fred.parquet", filters=[("series", "==", sample["rate_series"])])
    rates = _rates(fred, dates[dates.day_name() == sample["weekday"]], sample)
    opening, closing = map(lambda value: pd.Timedelta(f"{value}:00"), sample["primary_window"])
    rows["maturity_days"] = (rows.expiry - rows.timestamp_utc).dt.total_seconds() / 86400
    lower, upper = design["sample"]["maturity_days_open_left_closed_right"]
    present = (rows.date.isin(rates.date) & rows.timestamp_utc.ge(rows.date + opening)
               & rows.timestamp_utc.lt(rows.date + closing) & rows.maturity_days.gt(lower)
               & rows.maturity_days.le(upper))
    rows = rows.loc[present].merge(rates[["date", "rate"]], on="date", validate="many_to_one")
    rows["t"] = rows.maturity_days / sample["year_basis_days"]
    rows["discount"] = np.exp(-rows.rate * rows.t)
    rows["wp4_quarterly"] = _contract_mask(rows, sample)
    market_options = rows.loc[rows.kind.eq("option")].copy()
    coverage = market_options.groupby(CELL).agg(raw_trades=("kind", "size"),
                                               maturity_days=("maturity_days", "median"),
                                               wp4_quarterly=("wp4_quarterly", "any"),
                                               rate_known=("rate", lambda x: x.notna().any()))
    outright = pd.Series(True, index=rows.index)
    for name in _COMBO_COLUMNS:
        if name in rows and sample["filters"]["exclude_combo_legs"]:
            outright &= rows[name].isna() | rows[name].eq("")
    valid = np.isfinite(rows.price) & np.isfinite(rows.index_price) & rows.index_price.gt(0) & outright
    futures = rows.loc[rows.kind.eq("future") & valid & rows.price.gt(0)]
    future_stats = (futures.assign(basis=futures.price / futures.index_price).groupby(CELL)
                    .agg(future_basis=("basis", "median"), futures_trades=("basis", "size")))
    filters = sample["filters"]
    min_premium = filters["tick_underlying"] * filters["min_premium_ticks_exclusive"]
    options = rows.loc[rows.kind.eq("option") & valid & rows.price.gt(min_premium)
                       & np.isfinite(rows.strike) & rows.strike.gt(0) & rows.option_type.isin(["C", "P"])].copy()
    coverage = coverage.join(options.groupby(CELL).size().rename("clean_trades"))
    parity = parity_basis(options.loc[options.rate.notna()], design["forwards"]["minimum_paired_observations"],
                          design["forwards"]["minimum_paired_strikes"])
    coverage = coverage.join(future_stats).join(parity)
    coverage["forward_source"] = np.select([coverage.future_basis.notna(), coverage.parity_basis.notna()],
                                            ["same_expiry_future", "cash_parity"], default="missing_forward")
    basis = coverage.future_basis.combine_first(coverage.parity_basis).rename("basis")
    options = options.join(basis, on=CELL, validate="many_to_one")
    options = options.loc[options.basis.notna() & options.rate.notna()].copy()
    forward = options.index_price * options.basis
    options["log_m"] = np.log(options.strike / forward)
    calls = options.option_type.eq("C")
    options = options.loc[(calls & options.log_m.ge(0)) | (~calls & options.log_m.lt(0))].copy()
    options["iv"] = invert_black76(options.price * options.index_price, options.basis * options.index_price,
                                   options.strike, options.t, options.rate, options.option_type.eq("C"))
    options = options.loc[np.isfinite(options.iv) & options.iv.gt(0)]
    coverage = coverage.join(options.groupby(CELL).size().rename("otm_iv_trades"))
    for name in ("clean_trades", "otm_iv_trades", "futures_trades", "parity_pairs", "parity_strikes"):
        coverage[name] = coverage[name].fillna(0).astype(int)
    return options, coverage


def strike_quadrature(edges, nodes, weights):
    half = .5 * np.diff(edges)
    log_k = (.5 * (edges[:-1] + edges[1:])[:, None] + half[:, None] * nodes).ravel()
    dx = (half[:, None] * weights).ravel() * np.exp(-log_k)
    multipliers = np.stack([-np.ones_like(log_k), 2 * (1 - log_k), 3 * log_k * (2 - log_k),
                            4 * log_k**2 * (3 - log_k)])
    return log_k, multipliers * dx


def central(raw):
    mean, second, third, fourth = raw
    variance = second - mean**2
    if not np.all(np.isfinite(raw)) or variance <= 0:
        return np.full(3, np.nan)
    return np.array([variance, (third - 3 * mean * second + 2 * mean**3) / variance**1.5,
                     (fourth - 4 * mean * third + 6 * mean**2 * second - 3 * mean**4) / variance**2 - 3])


def convex_call_strip(strikes, calls):
    """Repair the observed interval's call slopes, without adding tail prices."""
    width = np.diff(strikes)
    slopes = np.diff(calls) / width
    projected = isotonic_regression(slopes, weights=width).x.clip(-1., 0.)
    curve = np.r_[0., np.cumsum(width * projected)]
    lower = np.max(np.maximum(1 - strikes, 0) - curve)
    upper = np.min(1 - curve)
    return curve + np.clip(np.mean(calls - curve), lower, upper)


def market_strip(group, design, year_days, nodes, weights):
    model = design["smile"]
    quotes = group.groupby(["strike", "option_type"], observed=True).agg(log_m=("log_m", "median"),
                                                                        iv=("iv", "median"))
    knots = quotes.groupby("log_m").iv.median().sort_index()
    x, iv = knots.index.to_numpy(), knots.to_numpy()
    n_put, n_call = np.count_nonzero(x < 0), np.count_nonzero(x > 0)
    row = {"put_strikes": n_put, "call_strikes": n_call, "status": "insufficient_strikes"}
    if min(n_put, n_call) < model["minimum_knots_per_wing"]:
        return row
    t = float(group.t.median())
    interpolate = PchipInterpolator(x, iv, extrapolate=False)
    atm_sd = float(interpolate(0)) * np.sqrt(t)
    coverage = min(-x[0], x[-1]) / atm_sd
    row.update(status="insufficient_wing_reach", maturity_days=t * year_days,
               k_min=x[0], k_max=x[-1], both_wings_atm_sd=coverage,
               wide_support=coverage >= model["wide_support_sensitivity_atm_standard_deviations"])
    if coverage < model["minimum_wing_size_atm_standard_deviations"]:
        return row
    edges = np.unique(np.r_[x, 0.])

    def integrate(edges):
        log_k, factors = strike_quadrature(edges, nodes, weights)
        vols = interpolate(np.clip(log_k, x[0], x[-1]))
        premium = black76(np.exp(log_k), t, vols, 0, log_k >= 0)
        return central(factors @ premium)

    finite = integrate(edges)
    tail_bounds = 12 * np.array([iv[0], iv[-1]]) * np.sqrt(t) + .5 * np.array([iv[0], iv[-1]])**2 * t
    expanded = np.r_[min(x[0] - 1, -tail_bounds[0]), edges, max(x[-1] + 1, tail_bounds[1])]
    # Subdivide wide extrapolation intervals to keep numerical quadrature stable.
    expanded = np.unique(np.r_[expanded, np.linspace(expanded[0], x[0], 24), np.linspace(x[-1], expanded[-1], 24)])
    flat = integrate(expanded)
    diagnostic_x = np.unique(np.r_[edges, .5 * (edges[:-1] + edges[1:])])
    diagnostic_k = np.exp(diagnostic_x)
    calls = black76(diagnostic_k, t, interpolate(diagnostic_x), 0, True)
    slopes = np.diff(calls) / np.diff(diagnostic_k)
    no_arbitrage = np.all((-1.00001 <= slopes) & (slopes <= .00001)) and np.all(np.diff(slopes) >= -1e-5)
    convex_calls = convex_call_strip(diagnostic_k, calls)
    convex_x, factors = strike_quadrature(diagnostic_x, nodes, weights)
    convex_k = np.exp(convex_x)
    convex_otm = np.maximum(0, np.interp(convex_k, diagnostic_k, convex_calls) - np.maximum(1 - convex_k, 0))
    convex = central(factors @ convex_otm)
    row.update(status="ok" if np.isfinite(finite).all() else "invalid_strip_variance",
               call_strip_convex_monotone=bool(no_arbitrage),
               convex_repair_max_abs_premium=float(np.max(np.abs(convex_calls - calls))),
               **dict(zip((f"market_{name}" for name in MOMENTS), finite)),
               **dict(zip((f"flat_iv_{name}" for name in MOMENTS), flat)),
               **dict(zip((f"convex_{name}" for name in MOMENTS), convex)))
    return row


def measure(options, coverage, models, design, year_days):
    nodes, weights = roots_legendre(design["smile"]["quadrature_order_strips"])
    rows = []
    for (date, expiry), group in options.groupby(CELL, sort=True):
        rows.append(dict(date=date, expiry=expiry, **market_strip(group, design, year_days, nodes, weights)))
    strips = pd.DataFrame(rows).set_index(CELL) if rows else pd.DataFrame(index=coverage.index[:0])
    outcome = coverage.rename(columns={"maturity_days": "archive_maturity_days"}).join(strips)
    if "status" not in outcome:
        outcome["status"] = np.nan
    outcome["status"] = outcome.status.fillna(pd.Series(np.select(
        [~outcome.rate_known, outcome.forward_source.eq("missing_forward"), outcome.clean_trades.eq(0)],
        ["missing_rate", "missing_forward", "no_clean_trades"], default="no_otm_iv"), index=outcome.index))
    outcome["has_wp4_variance"] = outcome.index.get_level_values("date").isin(
        models["SV"][1].index.intersection(models["SVJD"][1].index))
    moments = outcome.loc[outcome.status.eq("ok")].reset_index()
    if moments.empty:
        return outcome.reset_index(), moments
    common = moments.has_wp4_variance.to_numpy()
    maturity = moments.loc[common, "maturity_days"].to_numpy() / year_days
    for model, (params, path) in models.items():
        sub = moments.loc[common]
        variance = path.reindex(sub.date).to_numpy()
        c = cumulants(maturity, variance, params)
        full = np.column_stack((c[:, 1], c[:, 2] / c[:, 1]**1.5, c[:, 3] / c[:, 1]**2))
        finite = []
        for lo, hi, t, v in zip(sub.k_min, sub.k_max, maturity, variance):
            log_k, factors = strike_quadrature(np.array([lo, 0., hi]), nodes, weights)
            premium = price(1, np.exp(log_k), t, 0, v, params, log_k >= 0)
            finite.append(central(factors @ premium))
        for suffix, estimates in (("full", full), ("strip", np.array(finite).reshape(-1, 3))):
            labels = [f"{model.lower()}_{suffix}_{name}" for name in MOMENTS]
            moments.loc[common, labels] = estimates
    return outcome.reset_index(), moments


def summarize(coverage, surface, design):
    edges = design["sample"]["maturity_bin_edges_days"]
    groups = [f"{a}–{b}" for a, b in zip(edges, edges[1:])]
    coverage = coverage.assign(maturity_band=pd.cut(coverage.archive_maturity_days, edges, labels=groups))
    coverage_summary = coverage.groupby("maturity_band", observed=False).agg(
        raw_trades=("raw_trades", "sum"), date_expiries=("expiry", "size"), calendar_expiries=("expiry", "nunique"),
        dates=("date", "nunique"), clean_trades=("clean_trades", "sum"), otm_iv_trades=("otm_iv_trades", "sum"),
    )
    for tag in ("same_expiry_future", "cash_parity", "missing_forward"):
        coverage_summary[tag] = coverage.forward_source.eq(tag).groupby(coverage.maturity_band, observed=False).sum()
    coverage_summary["eligible_strips"] = coverage.status.eq("ok").groupby(coverage.maturity_band, observed=False).sum()
    coverage_summary["eligible_nonquarterly"] = (coverage.status.eq("ok") & ~coverage.wp4_quarterly).groupby(
        coverage.maturity_band, observed=False).sum()
    model_columns = [f"{model}_{style}_{name}" for model in ("sv", "svjd") for style in ("strip", "full")
                     for name in MOMENTS]
    market_columns = [f"{prefix}_{name}" for prefix in ("market", "flat_iv", "convex") for name in MOMENTS]
    rows = []
    if not surface.empty:
        surface = surface.assign(maturity_band=pd.cut(surface.maturity_days, edges, labels=groups))
        for band, group in surface.groupby("maturity_band", observed=True):
            common = group.loc[group.has_wp4_variance].dropna(subset=model_columns)
            row = {"maturity_band": band, "market_strips": len(group), "common_strips": len(common),
                   "common_dates": common.date.nunique(), "wide_common_strips": int(common.wide_support.sum()),
                   "convex_monotone_common_strips": int(common.call_strip_convex_monotone.sum()),
                   "common_same_expiry_future": int(common.forward_source.eq("same_expiry_future").sum()),
                   "common_parity_forward": int(common.forward_source.eq("cash_parity").sum())}
            row.update(group[market_columns].median().add_prefix("all_").to_dict())
            row.update(common[[*market_columns, *model_columns]].median().add_prefix("common_").to_dict())
            for name in MOMENTS:
                for model in ("sv", "svjd"):
                    error = (common[f"{model}_strip_{name}"] - common[f"market_{name}"]).abs()
                    row[f"{model}_{name}_mae"] = error.mean()
                    row[f"{model}_{name}_wide_mae"] = error.loc[common.wide_support].mean()
                    error_convex = (common[f"{model}_strip_{name}"] - common[f"convex_{name}"]).abs()
                    row[f"{model}_{name}_convex_mae"] = error_convex.mean()
            rows.append(row)
    return coverage_summary.reset_index(), pd.DataFrame(rows)


def figure(coverage, profile, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(8.1, 6.7), sharex=True, layout="constrained")
    bands = coverage.maturity_band.astype(str).to_list()
    x = np.arange(len(bands))
    axes[0].bar(x, coverage.date_expiries, color="#CDD8E3", label="Traded date–expiry cells")
    axes[0].bar(x, coverage.eligible_strips, color="#20767C", label="Usable OTM strips")
    axes[0].set_ylabel("Date–expiry cells")
    axes[0].legend(frameon=False)
    if not profile.empty:
        y = profile.set_index("maturity_band").reindex(bands)
        for key, label, style, color in (
            ("market", "Market, observed strip", "o-", "#101418"),
            ("sv_strip", "SV, identical strike bounds", "s-", "#1768A2"),
            ("svjd_strip", "SVJD, identical strike bounds", "^-", "#BD6239"),
            ("sv_full", "SV, full cumulants", "--", "#1768A2"),
            ("svjd_full", "SVJD, full cumulants", "--", "#BD6239"),
        ):
            axes[1].plot(x, y[f"common_{key}_excess_kurtosis"], style, color=color, label=label)
        axes[1].legend(frameon=False, ncol=2, fontsize=8)
    axes[1].set(ylabel="Median excess kurtosis", xlabel="Days to expiry")
    axes[1].set_xticks(x, bands)
    axes[1].axhline(0, color="#A8B1B8", linewidth=.8, zorder=-1)
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(destination.with_suffix(".png"), dpi=190)
    fig.savefig(destination.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    design = yaml.safe_load(DESIGN.read_bytes())
    config = yaml.safe_load(args.config.read_bytes())
    models, wp4, hashes = read_wp4(args.analysis_dir, args.config, args.cache)
    options, coverage = read_strips(args.cache, config["sample"], design)
    if coverage.empty:
        raise ValueError("The historical archive has no option expiry cells in the requested sample")
    empirical, surface = measure(options, coverage, models, design, config["sample"]["year_basis_days"])
    bands, profile = summarize(empirical, surface, design)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tables = {"expiry_coverage.csv": empirical, "maturity_coverage.csv": bands,
              "expiry_moments.csv": surface, "maturity_profile.csv": profile}
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False)
    figure(bands, profile, out / "maturity_excess_kurtosis")
    outputs = [*tables, "maturity_excess_kurtosis.png", "maturity_excess_kurtosis.pdf"]
    sources = ("moments.py", "pricing.py", "panel.py", "analysis_panel.py")
    manifest = {"run_id": out.name, "wp4_run_id": wp4, "stage": "WP5-U1", "seed": config["seed"],
                "posthoc_sensitivity": "Project call slopes within observed strike interval after inspecting raw shape checks",
                "inputs": {**hashes, DESIGN.name: sha(DESIGN)},
                "sources": {name: sha(ROOT / "src" / name) for name in sources},
                "outputs": {name: sha(out / name) for name in outputs},
                "elapsed_seconds": perf_counter() - started,
                "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    (out / "u1_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"raw_trades": int(empirical.raw_trades.sum()), "date_expiry_cells": len(empirical),
                      "eligible_strips": len(surface), "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
