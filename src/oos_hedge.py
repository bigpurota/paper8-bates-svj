"""One-week conditional BTC option prices and an inverse futures delta hedge."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from .analysis_panel import _COMBO_COLUMNS, _contract_mask, _utc, load_analysis_panel
from .estimate import OptionPanel, _PreparedPanel, _fit_prepared
from .fit_progress import json_digest, read_checked, write_checked
from .historical_design import HISTORICAL_CONFIG, ROOT, historical
from .panel import invert_black76
from .pricing import BatesParams, price
from .pricing_checks import table1_checks
from .run_analysis import option_panel, sha256, verify_archive, verify_forward_audit, verify_preregistration, verify_simulations

MODELS = ("BS", "SV", "SVJD")
WEEK = pd.Timedelta(days=7)
OPTION_KEYS = ["instrument_name", "expiry", "strike", "option_type"]
REPORT_FILES = ("oos_pricing.csv", "oos_hedge.csv", "oos_week_coverage.csv", "oos_fit_status.csv",
                "oos_hedge.pdf", "speech_values.csv")


def _market_legs(cache, sample):
    path = cache / "deribit_trades.parquet"
    open_at, close_at = sample["primary_window"]
    window = f"{open_at[:2]}-{close_at[:2]}"
    fields = {"kind", "date", "expiry", "timestamp_utc", "price", "instrument_name", "trade_id", "strike", "option_type",
              "index_price", "is_quarterly", "settlement"}
    tags = {*_COMBO_COLUMNS, "trade_seq", "block_trade_id", "block_rfq_id"}
    rows = pd.read_parquet(path, columns=sorted(fields | tags.intersection(pq.read_schema(path).names)),
                           filters=[("currency", "==", sample["primary_currency"]), ("window", "==", window)])
    rows["date"] = _utc(rows["date"]).dt.normalize()
    rows["timestamp_utc"] = _utc(rows["timestamp_utc"])
    rows["expiry"] = _utc(rows["expiry"])
    day = rows["expiry"].dt.normalize()
    rows["expiry"] = rows["expiry"].mask(rows["expiry"].eq(day), day + pd.Timedelta(hours=8))
    rows = rows.loc[rows["date"].between(sample["start_date"], sample["end_date"])
                    & rows["date"].dt.day_name().eq(sample["weekday"])
                    & rows["timestamp_utc"].ge(rows["date"] + pd.Timedelta(open_at + ":00"))
                    & rows["timestamp_utc"].lt(rows["date"] + pd.Timedelta(close_at + ":00"))
                    & rows["expiry"].gt(rows["timestamp_utc"]) & _contract_mask(rows, sample)
                    & np.isfinite(rows["price"]) & rows["price"].gt(0)
                    & rows["instrument_name"].notna() & rows["instrument_name"].ne("")].copy()
    for tag in tags.difference({"trade_seq"}).intersection(rows):
        rows = rows.loc[rows[tag].isna() | rows[tag].eq("")]
    order = ["timestamp_utc"] + (["trade_seq"] if "trade_seq" in rows else [])
    rows = rows.sort_values(order, kind="stable")
    return rows.loc[rows["kind"].eq("option")], rows.loc[rows["kind"].eq("future")]


def _matching_future(options, futures, tolerance, direction):
    quotes = futures[["date", "expiry", "timestamp_utc", "price", "instrument_name"]].rename(columns={
        "timestamp_utc": "future_at", "price": "future_price", "instrument_name": "future_instrument",
    })
    queries = options[["date", "expiry", "timestamp_utc"]].assign(query=np.arange(len(options)))
    joined = pd.merge_asof(queries.sort_values("timestamp_utc", kind="stable"), quotes,
                           left_on="timestamp_utc", right_on="future_at", by=["date", "expiry"],
                           direction=direction, tolerance=tolerance, allow_exact_matches=False)
    result = joined.sort_values("query")[["future_at", "future_price", "future_instrument"]]
    result.index = options.index
    return result


def _pair_legs(entries, raw_options, futures, tolerance):
    """Use actual prints for both legs and keep chronological order at each end."""
    before = _matching_future(entries, futures, tolerance, "backward").add_prefix("decision_")
    opening = _matching_future(entries, futures, tolerance, "forward").add_prefix("entry_")
    exits = raw_options.drop_duplicates(["date", *OPTION_KEYS]).copy()
    exit_futures = _matching_future(exits, futures, tolerance, "forward")
    exits = exits[["date", *OPTION_KEYS, "timestamp_utc", "price"]].join(exit_futures)
    exits = exits.rename(columns={key: "exit_" + key for key in (
        "date", "timestamp_utc", "price", "future_at", "future_price", "future_instrument",
    )})
    pairs = entries.join(before).join(opening).assign(exit_date=lambda f: f["date"] + WEEK).merge(
        exits, on=["exit_date", *OPTION_KEYS], how="left", validate="one_to_one",
    )
    paired = (pairs["entry_future_instrument"].notna() & pairs["exit_future_instrument"].notna()
              & pairs["entry_future_instrument"].eq(pairs["exit_future_instrument"])
              & pairs["entry_future_instrument"].eq(pairs["decision_future_instrument"]))
    return pairs.assign(
        both_futures=paired,
        prior_future_age_s=(pairs["timestamp_utc"] - pairs["decision_future_at"]).dt.total_seconds(),
        entry_future_lag_s=(pairs["entry_future_at"] - pairs["timestamp_utc"]).dt.total_seconds(),
        exit_future_lag_s=(pairs["exit_future_at"] - pairs["exit_timestamp_utc"]).dt.total_seconds(),
    )


def _fit_week(day, frame):
    if frame[OPTION_KEYS].drop_duplicates().shape[0] < 9:
        return {"day": day, "n_trades": len(frame), "fits": [], "status": "insufficient_contracts"}
    market = _PreparedPanel(option_panel(frame, OptionPanel))
    fits = []
    for name in MODELS:
        result = _fit_prepared(market, name, None, False, 150)
        nfev = result.nfev
        if not result.success:
            result = _fit_prepared(market, name, None, False, 300)
            nfev += result.nfev
        fits.append({"model": name, "success": bool(result.success), "variance": float(result.variance[0]),
                     "params": asdict(result.params), "nfev": nfev, "at_bounds": list(result.at_bounds)})
    return {"day": day, "n_trades": len(frame), "fits": fits,
            "status": "ok" if all(item["success"] for item in fits) else "optimizer_failed"}


def _weekly_fits(frame, calibration_day, last_day, jobs, checkpoint, fingerprint):
    outputs = {}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        active = {}
        eligible = frame.loc[frame["date"].between(calibration_day, last_day - WEEK)]
        for date, rows in eligible.groupby("date", sort=True):
            day = date.strftime("%Y-%m-%d")
            path = checkpoint / f"{day}.json"
            try:
                stored = read_checked(path)
                if stored["fingerprint"] == fingerprint and stored["day"] == day:
                    outputs[date] = stored
                    continue
            except (OSError, KeyError, ValueError):
                pass
            active[pool.submit(_fit_week, day, rows)] = (date, path)
        total = len(active) + len(outputs)
        print(f"U2 eligible training weeks {total}, restored {len(outputs)}", flush=True)
        for future in as_completed(active):
            date, path = active[future]
            output = future.result() | {"fingerprint": fingerprint}
            write_checked(path, output)
            outputs[date] = output
            if len(outputs) % 10 == 0 or len(outputs) == total:
                print(f"U2 weekly fits saved {len(outputs)}/{total}", flush=True)
    return outputs


def _fitted_price(rows, forwards, variance, params):
    return price(forwards, rows["strike"], rows["maturity"], rows["rate"], variance, params, rows["is_call"])


def _price_errors(rows, fits, tick):
    fwd = rows["forward"].to_numpy()
    index = rows["index_price"].to_numpy()
    black_args = fwd, rows["strike"], rows["maturity"], rows["rate"], rows["is_call"]
    observed = rows["price"].to_numpy()
    actual_iv = invert_black76(observed * index, *black_args)
    errors = {}
    for model in fits:
        estimated = _fitted_price(rows, fwd, model["variance"], BatesParams(**model["params"]))
        modeled_iv = invert_black76(estimated, *black_args)
        errors[model["model"]] = np.column_stack(((estimated / index - observed) / tick, 100 * (modeled_iv - actual_iv)))
    common = np.isfinite(np.column_stack([error[:, 1] for error in errors.values()])).all(axis=1)
    for error in errors.values():
        error[~common, 1] = np.nan
    return errors, int(common.sum())


def _hedge_face(rows, variance, params):
    future = rows["decision_future_price"].to_numpy()
    basis = future / rows["index_price"].to_numpy()
    bump = 0.0001
    upper = future * (1 + bump)
    lower = future * (1 - bump)
    v_plus = _fitted_price(rows, upper, variance, params) * basis / upper
    v_minus = _fitted_price(rows, lower, variance, params) * basis / lower
    return -(v_plus - v_minus) * future / (2 * bump)


def inverse_future_pnl(face, opening, closing):
    return face * (1 / opening - 1 / closing)


def _report(pricing, pairs, fits, sample, cutoff):
    coverage, price_errors, hedge_errors = [], {model: [] for model in MODELS}, {
        model: [] for model in ("unhedged", *MODELS)}
    days = pd.date_range(cutoff.normalize() + WEEK, pd.Timestamp(sample["end_date"], tz="UTC"), freq="7D")
    tick = sample["filters"]["tick_underlying"]
    for day in days:
        train = fits.get(day - WEEK)
        good = train is not None and train["status"] == "ok"
        targets = pricing.loc[pricing["date"].eq(day)]
        positions = pairs.loc[pairs["date"].eq(day)]
        matched = positions.loc[positions["both_futures"]]
        training_ready = day - WEEK + pd.Timedelta(sample["primary_window"][1] + ":00")
        if good and not matched.empty and not matched["timestamp_utc"].gt(max(training_ready, cutoff)).all():
            raise ValueError("A hedge opens before its estimation inputs are available")
        iv_n = 0
        if good and not targets.empty:
            errors, iv_n = _price_errors(targets, train["fits"], tick)
            for name, result in errors.items():
                price_errors[name].append(result)
        if good and not matched.empty:
            change = (matched["exit_price"] - matched["price"]).to_numpy()
            entry = matched["entry_future_price"].to_numpy()
            exit_ = matched["exit_future_price"].to_numpy()
            hedge_errors["unhedged"].append(change)
            for model in train["fits"]:
                face = _hedge_face(matched, model["variance"], BatesParams(**model["params"]))
                hedge_errors[model["model"]].append(change + inverse_future_pnl(face, entry, exit_))
        coverage.append({"date": day.date(), "training_date": (day-WEEK).date(),
                         "training_ready_utc": max(training_ready, cutoff),
                         "training_status": train["status"] if train else "missing_wednesday",
                         "conditional_price_quotes_available": len(targets),
                         "conditional_price_quotes_compared": len(targets) if good else 0,
                         "iv_quotes_compared": iv_n, "hedge_entries": len(positions),
                         "matched_option_exits": int(positions["exit_timestamp_utc"].notna().sum()),
                         "matched_all_legs": len(matched), "hedge_pairs_compared": len(matched) if good else 0,
                         "pairs_expiries": int(matched["expiry"].nunique()) if good else 0,
                         "first_entry_option_at": matched["timestamp_utc"].min() if good else pd.NaT,
                         "last_entry_future_at": matched["entry_future_at"].max() if good else pd.NaT,
                         "first_exit_option_at": matched["exit_timestamp_utc"].min() if good else pd.NaT,
                         "last_exit_future_at": matched["exit_future_at"].max() if good else pd.NaT,
                         "max_prior_future_age_s": matched["prior_future_age_s"].max() if good else None,
                         "max_entry_future_lag_s": matched["entry_future_lag_s"].max() if good else None,
                         "max_exit_future_lag_s": matched["exit_future_lag_s"].max() if good else None})
    if not price_errors["BS"] or sum(len(a) for a in hedge_errors["BS"]) < 2:
        raise ValueError("U2 needs a common forecast and at least two matched hedge positions")
    price_rows, hedge_rows = [], []
    for name, vectors in price_errors.items():
        delta = np.concatenate(vectors)
        valid_iv = delta[np.isfinite(delta[:, 1]), 1]
        price_rows.append({"model": name, "quotes": len(delta), "wednesdays": len(vectors), "iv_quotes": len(valid_iv),
                           "rmse_ticks": float(np.sqrt(np.mean(delta[:, 0]**2))),
                           "rmse_iv_pp": float(np.sqrt(np.mean(valid_iv**2))) if len(valid_iv) else None})
    for name, vectors in hedge_errors.items():
        pnl = np.concatenate(vectors)
        hedge_rows.append({"model": name, "pairs": len(pnl), "wednesdays": len(vectors),
                           "mean_btc": float(pnl.mean()), "sd_btc": float(pnl.std(ddof=1)),
                           "variance_btc2": float(pnl.var(ddof=1))})
    return pd.DataFrame(price_rows), pd.DataFrame(hedge_rows), pd.DataFrame(coverage)


def _figure(path, pricing, hedging):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.75), layout="constrained")
    for ax, frame, column, title, unit in (
        (axes[0], pricing, "rmse_ticks", "One-week price RMSE", "Ticks (0.0001 BTC)"),
        (axes[1], hedging, "sd_btc", "Weekly hedge P&L standard deviation", "BTC per one BTC option"),
    ):
        palette = {"BS": "#69899a", "SV": "#286e68", "SVJD": "#9b5038", "unhedged": "#a7a5a4"}
        ax.bar(frame["model"], frame[column], color=frame["model"].map(palette))
        ax.set(title=title, ylabel=unit)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
    fig.savefig(path)
    plt.close(fig)


def _export(out, price_rows, hedge_rows, coverage, fits):
    price_rows.to_csv(out / "oos_pricing.csv", index=False)
    hedge_rows.to_csv(out / "oos_hedge.csv", index=False)
    coverage.to_csv(out / "oos_week_coverage.csv", index=False)
    status = [{"training_date": row["day"], "n_trades": row["n_trades"], "status": row["status"],
               **{key: item[key] for key in ("model", "success", "nfev")}, "at_bounds": " ".join(item["at_bounds"])}
              for _, row in sorted(fits.items()) for item in row["fits"]]
    pd.DataFrame(status).to_csv(out / "oos_fit_status.csv", index=False)
    best_price = price_rows.loc[price_rows["rmse_ticks"].idxmin()]
    models = hedge_rows.loc[hedge_rows["model"].ne("unhedged")]
    best_hedge = models.loc[models["sd_btc"].idxmin()]
    price_model, hedge_model = best_price["model"], best_hedge["model"]
    price_value = best_price["rmse_ticks"]
    black_value = price_rows.set_index("model").loc["BS", "rmse_ticks"]
    sentences = {"best_price_model": price_model, "best_hedge_model": hedge_model,
                 "rmse_best": f"{price_value:.2f}", "rmse_bs": f"{black_value:.2f}",
                 "same_or_not_sentence": ("The same model leads both comparisons in this sample."
                                           if price_model == hedge_model else "The two comparisons favor different models.")}
    pd.DataFrame([{"key": f"us.u2.{key}", "value": value} for key, value in sentences.items()]).to_csv(
        out / "speech_values.csv", index=False)
    _figure(out / "oos_hedge.pdf", price_rows, hedge_rows)


def run(config_path, cache, audit, simulations, out, jobs):
    started = perf_counter()
    config = yaml.safe_load(config_path.read_text())
    sample = config["sample"]
    if not historical(config):
        raise ValueError("U2 uses the frozen historical design")
    inputs = verify_preregistration(config_path, ROOT) | verify_archive(cache, sample, config_path)
    inputs |= verify_forward_audit(audit, cache, ROOT, config_path)
    files, _ = verify_simulations(simulations, config, config_path, ROOT)
    inputs |= files | {Path(__file__), ROOT / "docs/preregistration/u2_historical.md"} | {
        ROOT / "src" / name for name in ("analysis_panel.py", "estimate.py", "pricing.py", "fit_progress.py",
                                        "run_analysis.py", "pricing_checks.py", "paper_numbers.yaml")}
    checks = table1_checks()
    if len(checks) != 25 or not all(row["within_tolerance"] for row in checks):
        raise ValueError("WP1 Table 1 price check failed")
    digests = {str(path): sha256(path) for path in sorted(inputs)}
    design = sample["moneyness"]["sigma_atm_calibration"]
    calibration_day = pd.Timestamp(design["final_wednesday_inclusive"], tz="UTC")
    cutoff = calibration_day + pd.Timedelta(sample["primary_window"][1] + ":00")
    panel = load_analysis_panel(cache, config_path)
    if panel.sigma_atm is None or not panel.calibration_n:
        raise ValueError("Historical ATM calibration is unavailable")
    tolerance = pd.Timedelta(minutes=sample["forward"]["max_match_minutes"])
    options, futures = _market_legs(cache, sample)

    def preceding(rows):
        return _matching_future(rows, futures, tolerance, "backward")["future_price"]

    opening = load_analysis_panel(cache, config_path, forward_method=preceding).panel
    keys = ["date", "instrument_name", "timestamp_utc", "trade_id"]
    ordinary_ids = options.loc[options["trade_id"].notna(), keys].drop_duplicates()
    opening = opening.merge(ordinary_ids, on=keys, how="inner", validate="one_to_one")
    last_day = pd.Timestamp(sample["end_date"], tz="UTC")
    opening = opening.loc[opening["timestamp_utc"].gt(cutoff) & opening["date"].le(last_day - WEEK)]
    opening = opening.sort_values("timestamp_utc", kind="stable")
    opening = opening.drop_duplicates(["date", *OPTION_KEYS])
    pairs = _pair_legs(opening, options, futures, tolerance)
    print(f"U2 validated {len(panel.panel):,} pricing rows and {int(pairs['both_futures'].sum()):,} potential hedge pairs",
          flush=True)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / ".checkpoints"
    checkpoint.mkdir(exist_ok=True)
    fits = _weekly_fits(panel.panel, calibration_day, last_day, jobs, checkpoint, json_digest(digests))
    pricing, hedging, coverage = _report(panel.panel, pairs, fits, sample, cutoff)
    with TemporaryDirectory(prefix=".u2-", dir=out) as temporary:
        stage = Path(temporary)
        _export(stage, pricing, hedging, coverage, fits)
        if any(sha256(Path(path)) != checksum for path, checksum in digests.items()):
            raise ValueError("U2 inputs changed during evaluation")
        record = {"status": "complete", "run_id": out.name, "sample_design": config["historical"]["design"],
                  "conditional_on_target_forward": True, "atm_cutoff_utc": cutoff.isoformat(),
                  "atm_trade_count": panel.calibration_n, "atm_scale": panel.sigma_atm,
                  "jobs": jobs, "elapsed_seconds": perf_counter() - started,
                  "input_sha256": digests, "outputs": {name: sha256(stage / name) for name in REPORT_FILES}}
        (stage / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        for name in (*REPORT_FILES, "manifest.json"):
            (stage / name).replace(out / name)
    print(pricing.to_string(index=False), hedging.to_string(index=False), sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / HISTORICAL_CONFIG)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--forward-audit", type=Path, required=True)
    parser.add_argument("--simulations", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(args.config.resolve(), args.cache.resolve(), args.forward_audit.resolve(), args.simulations.resolve(),
        args.out_dir.resolve(), args.jobs)


if __name__ == "__main__":
    main()
