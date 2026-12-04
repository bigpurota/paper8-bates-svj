"""Audit the archived trade panel and test the venue's inverse-option IV convention."""

from __future__ import annotations

import argparse
import fcntl
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import yaml
from scipy.special import ndtr

GROUPS = ["currency", "date", "window", "expiry"]
OPTION_FIELDS = [
    *GROUPS, "instrument_name", "trade_id", "timestamp", "price", "iv", "index_price", "strike", "option_type",
    "is_quarterly", "settlement", "block_trade_id", "combo_id", "combo_trade_id",
]


def black76(strike, year_fraction, volatility, rate, is_call):
    """Discounted Black-76 premium divided by the forward."""
    total_volatility = volatility * np.sqrt(year_fraction)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = -np.log(strike) / total_volatility + total_volatility / 2
        d2 = d1 - total_volatility
    sign = np.where(is_call, 1, -1)
    price = sign * (ndtr(sign * d1) - strike * ndtr(sign * d2))
    intrinsic = np.maximum(sign * (1 - strike), 0)
    return np.exp(-rate * year_fraction) * np.where(total_volatility > 0, price, intrinsic)


def invert_black76(premium, forward, strike, year_fraction, rate, is_call) -> np.ndarray:
    """Return annualized volatility in decimals and NaN outside the model's bounds."""
    premium, forward, strike, year_fraction, rate, is_call = np.broadcast_arrays(
        np.asarray(premium, float), np.asarray(forward, float), np.asarray(strike, float),
        np.asarray(year_fraction, float), np.asarray(rate, float), np.asarray(is_call, bool),
    )
    shape = premium.shape
    valid = np.isfinite(premium) & np.isfinite(forward) & np.isfinite(strike)
    valid &= np.isfinite(year_fraction) & np.isfinite(rate)
    valid &= (forward > 0) & (strike > 0) & (year_fraction > 0) & (premium >= 0)
    normal = premium[valid] / forward[valid]
    strike = strike[valid] / forward[valid]
    years, rates, calls = year_fraction[valid], rate[valid], is_call[valid]
    minimum = black76(strike, years, 0, rates, calls)
    maximum = black76(strike, years, 50, rates, calls)
    within_bounds = (normal >= minimum - 1e-14) & (normal < maximum)
    low = np.zeros_like(normal)
    high = np.full_like(normal, 50.0)
    for _ in range(37):
        mid = (low + high) / 2
        too_low = black76(strike, years, mid, rates, calls) < normal
        low = np.where(too_low, mid, low)
        high = np.where(too_low, high, mid)
    solution = np.where(normal <= minimum + 1e-14, 0, (low + high) / 2)
    result = np.full(shape, np.nan)
    result[valid] = np.where(within_bounds, solution, np.nan)
    return result


def mechanics_summary(trades: Path) -> pd.DataFrame:
    fields = [
        "date", "currency", "kind", "window", "expiry", "instrument_name", "timestamp",
        "is_quarterly", "settlement", "price", "iv", "index_price", "strike",
        "block_trade_id", "combo_id", "combo_trade_id",
    ]
    import pyarrow.parquet as pq

    summaries = []
    for batch in pq.ParquetFile(trades).iter_batches(columns=fields, batch_size=160_000):
        rows = batch.to_pandas()
        rows["has_iv"] = rows["iv"].notna()
        rows["is_block"] = rows["block_trade_id"].notna()
        rows["is_combo"] = rows["combo_id"].notna() | rows["combo_trade_id"].notna()
        rows["underlying_log_moneyness"] = np.log(
            rows["strike"].where(rows["strike"] > 0) / rows["index_price"].where(rows["index_price"] > 0)
        )
        group_fields = ["date", "currency", "kind", "window", "expiry", "settlement", "is_quarterly"]
        summaries.append(rows.groupby(group_fields, dropna=False, observed=True).agg(
            rows=("instrument_name", "size"), with_iv=("has_iv", "sum"),
            block_rows=("is_block", "sum"), combo_rows=("is_combo", "sum"),
            moneyness_n=("underlying_log_moneyness", "count"),
            moneyness_sum=("underlying_log_moneyness", "sum"),
        ).reset_index())
    if not summaries:
        raise ValueError(f"No historical trades available in {trades}")
    result = pd.concat(summaries).groupby(group_fields, dropna=False, observed=True).sum().reset_index()
    result["mean_log_strike_over_index"] = (
        result.pop("moneyness_sum") / result["moneyness_n"].replace(0, np.nan)
    )
    return result


def moneyness_distribution(options: pd.DataFrame) -> pd.DataFrame:
    ratio = options["strike"].where(options["strike"] > 0) / options["index_price"].where(
        options["index_price"] > 0
    )
    options = options.assign(log_strike_over_index=np.log(ratio))
    groups = ["currency", "window", "settlement", "is_quarterly", "option_type"]
    quantiles = options.groupby(groups, observed=True, dropna=False)["log_strike_over_index"].quantile(
        [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).unstack()
    return quantiles.rename(columns=lambda value: f"p{int(value * 100):02d}").reset_index()


def forward_observations(path: Path, options: pd.DataFrame, max_match_minutes: float) -> pd.DataFrame:
    from pyarrow.dataset import field

    fields = [*GROUPS, "timestamp", "price", "mark_price", "index_price"]
    dated_inverse_future = (field("kind") == "future") & (field("settlement") == "inverse")
    futures = pd.read_parquet(
        path, columns=fields, filters=dated_inverse_future & field("expiry").is_valid(),
    ).dropna(subset=[*GROUPS, "timestamp"])
    futures = futures.rename(columns={"mark_price": "future_mark_price"})
    futures["trade_basis"] = futures["price"] / futures["index_price"]
    futures["mark_basis"] = futures["future_mark_price"] / futures["index_price"]
    values = ["price", "future_mark_price", "trade_basis", "mark_basis"]
    futures[values] = futures[values].where(futures[values] > 0)
    daily = futures.groupby(GROUPS, observed=True)[values].median().add_prefix("median_")
    nearest_data = futures.groupby([*GROUPS, "timestamp"], observed=True)[values].median().reset_index()
    nearest_data = nearest_data.assign(future_timestamp=nearest_data["timestamp"])
    tolerance = int(60_000 * max_match_minutes)
    observations = options.merge(daily, on=GROUPS, how="left").sort_values("timestamp")
    nearest_data = nearest_data.sort_values("timestamp")
    observations = pd.merge_asof(
        observations, nearest_data, on="timestamp", by=GROUPS,
        direction="nearest", tolerance=tolerance, suffixes=("", "_future"),
    )
    preceding, following = (
        pd.merge_asof(
            observations[[*GROUPS, "timestamp"]],
            nearest_data[[*GROUPS, "timestamp", "future_timestamp", "mark_basis", "future_mark_price"]],
            on="timestamp", by=GROUPS, direction=direction, tolerance=tolerance,
        )
        for direction in ("backward", "forward")
    )
    interval = following["future_timestamp"] - preceding["future_timestamp"]
    weight = (observations["timestamp"] - preceding["future_timestamp"]) / interval
    for name in ("mark_basis", "future_mark_price"):
        interpolated = preceding[name] + (following[name] - preceding[name]) * weight
        observations[f"interpolated_{name}"] = interpolated.where(interval > 0, observations[name])
    return observations


def rate_at_trade(fred: Path, options: pd.DataFrame, series: str) -> np.ndarray:
    rates = pd.read_parquet(fred, filters=[("series", "==", series)]).dropna(subset=["value"])
    rates = rates.assign(date=pd.to_datetime(rates["date"])).sort_values("date")
    dates = pd.DataFrame(dict(row=np.arange(len(options)), date=pd.to_datetime(options["date"])))
    matched = pd.merge_asof(
        dates.sort_values("date"), rates[["date", "value"]], on="date",
        direction="backward", allow_exact_matches=False,
    )
    return matched.sort_values("row")["value"].to_numpy() / 100


def iv_audit(trades: Path, fred: Path, options: pd.DataFrame, config: dict) -> pd.DataFrame:
    threshold = config["iv_audit"]["max_abs_error_percentage_points_exclusive"]
    target = config["iv_audit"]["min_matching_fraction_inclusive"]
    options = options.loc[options["settlement"] == "inverse"].copy()
    options = forward_observations(trades, options, config["forward"]["max_match_minutes"])
    years = (options["expiry"] - pd.to_datetime(options["timestamp"], unit="ms", utc=True)).dt.total_seconds()
    years = years.to_numpy() / (config["year_basis_days"] * 86400)
    rate = rate_at_trade(fred, options, config["rate_series"])
    is_call = options["option_type"].to_numpy() == "C"
    spot = options["index_price"].to_numpy()
    premium = options["price"].to_numpy()
    venue_iv = options["iv"].to_numpy()
    forward_candidates = {
        "index": spot,
        "daily_median_future_trade_basis": spot * options["median_trade_basis"].to_numpy(),
        "daily_median_future_mark_basis": spot * options["median_mark_basis"].to_numpy(),
        "nearest_future_trade_price": options["price_future"].to_numpy(),
        "nearest_future_trade_basis": spot * options["trade_basis"].to_numpy(),
        "nearest_future_mark_basis": spot * options["mark_basis"].to_numpy(),
        "nearest_future_mark_price": options["future_mark_price"].to_numpy(),
        "interpolated_future_mark_price": options["interpolated_future_mark_price"].to_numpy(),
        "exact_timestamp_future_mark_price": options["future_mark_price"].where(
            options["timestamp"] == options["future_timestamp"]
        ).to_numpy(),
        "interpolated_future_mark_basis": spot * options["interpolated_mark_basis"].to_numpy(),
    }
    start, end = config.get("start_date"), config.get("end_date")
    within_preregistered = pd.to_datetime(options["date"]).between(pd.Timestamp(start), pd.Timestamp(end))
    primary_open, primary_close = (int(hour.split(":")[0]) for hour in config["primary_window"])
    primary_window = f"{primary_open:02d}-{primary_close:02d}"
    maturities = config["maturities"]
    main = (within_preregistered & options["is_quarterly"] & (options["window"] == primary_window)
            & (years * config["year_basis_days"] > maturities["min_days_exclusive"])
            & (years * config["year_basis_days"] <= maturities["max_days_inclusive"]))
    populations = [("all_inverse", np.ones(len(options), dtype=bool)), ("primary_design", main.to_numpy())]
    for currency in options["currency"].unique():
        for name, mask in tuple(populations[:2]):
            populations.append((f"{currency}_{name}", mask & (options["currency"].to_numpy() == currency)))

    records = []
    for name, forward in forward_candidates.items():
        alternatives = [("premium_times_forward", forward, 0.0)]
        if name != "index":
            alternatives.extend([("premium_times_index", spot, 0.0),
                                 ("premium_times_forward_discounted_DTB3", forward, rate)])
        alternatives.append(("premium_times_index_discounted_DTB3", spot, rate))
        for convention, conversion, discount_rate in alternatives:
            calculated = invert_black76(
                premium * conversion, forward, options["strike"], years, discount_rate, is_call
            ) * 100
            errors = abs(calculated - venue_iv)
            for population, mask in populations:
                n_total = int(mask.sum())
                observed = mask & np.isfinite(venue_iv)
                n_observed = int(observed.sum())
                available = observed & np.isfinite(forward)
                valid = observed & np.isfinite(errors)
                n_valid = int(valid.sum())
                matches = int(np.count_nonzero(valid & (errors < threshold)))
                ratio = matches / n_observed if n_observed else np.nan
                records.append(dict(
                    population=population, forward=name, convention=convention, total_trades=n_total,
                    venue_iv_available=n_observed, forward_available=int(available.sum()),
                    inverted=n_valid, matches=matches, match_fraction=ratio,
                    match_fraction_all_trades=matches / n_total if n_total else np.nan,
                    match_fraction_given_inversion=matches / n_valid if n_valid else np.nan,
                    median_abs_error_pp=np.median(errors[valid]) if n_valid else np.nan,
                    p95_abs_error_pp=np.quantile(errors[valid], 0.95) if n_valid else np.nan,
                    target_passed=bool(ratio >= target),
                ))
    return pd.DataFrame(records).sort_values(["population", "match_fraction"], ascending=[True, False])


def match_native_tickers(options: pd.DataFrame, ticks: pd.DataFrame, tolerance_ms: int,
                         direction: str = "nearest", exact_allowed: bool = True) -> pd.DataFrame:
    """Match only the same instrument and exchange-reported index price."""
    keys = ["instrument_name", "index_price"]
    ticks = ticks.rename(columns={"timestamp": "ticker_timestamp"})
    ticks = ticks.sort_values("captured_at").drop_duplicates([*keys, "ticker_timestamp"], keep="last")
    return pd.merge_asof(
        options.sort_values("timestamp"), ticks.sort_values("ticker_timestamp"),
        left_on="timestamp", right_on="ticker_timestamp", by=keys, direction=direction,
        tolerance=tolerance_ms, allow_exact_matches=exact_allowed,
    )


def native_ticker_iv_audit(cache: Path, options: pd.DataFrame, config: dict,
                           ticker_coverage: dict) -> pd.DataFrame:
    tickers = pd.read_parquet(cache / ticker_coverage["file"])
    source_day = ticker_coverage["date"]
    coverage = json.loads((cache / "deribit_coverage.json").read_text())
    windows = [window for window in coverage["trades"]["windows"]
               if window["date"] == source_day and window["kind"] == "option" and window["archived"]]
    tape_source = "official_deribit_archive"
    if len(windows) != 4 and ticker_coverage.get("native_tape"):
        options = pd.read_parquet(cache / ticker_coverage["native_tape"]["file"])
        tape_source = "exchange_tape_via_tardis"
    tape = options.loc[(pd.to_datetime(options["date"]) == pd.Timestamp(source_day)) &
                       (options["settlement"] == "inverse")].copy()
    options = tape.dropna(subset=["expiry", "index_price"])
    threshold = config["iv_audit"]["max_abs_error_percentage_points_exclusive"]
    target = config["iv_audit"]["min_matching_fraction_inclusive"]
    strata = (
        ("exact_time", 0, "nearest", True), ("nearest_within_10ms", 10, "nearest", True),
        ("nearest_within_1s", 1000, "nearest", True),
        ("prior_within_1s", 1000, "backward", False), ("later_within_1s", 1000, "forward", False),
    )
    groups = [(currency, window) for currency in ("all", "BTC", "ETH")
              for window in ("all", *sorted(tape["window"].unique()))]
    group_totals = {}
    for currency, window in groups:
        rows = tape if currency == "all" else tape.loc[tape["currency"] == currency]
        rows = rows if window == "all" else rows.loc[rows["window"] == window]
        group_totals[currency, window] = len(rows), int(rows["iv"].notna().sum())

    records = []
    for stratum, tolerance, direction, allow_exact in strata:
        matched = match_native_tickers(options, tickers, tolerance, direction, allow_exact)
        ages = matched["ticker_timestamp"] - matched["timestamp"]
        capture_lag = (
            pd.to_datetime(matched["captured_at"], format="ISO8601", utc=True) -
            pd.to_datetime(matched["ticker_timestamp"], unit="ms", utc=True)
        ).dt.total_seconds() * 1000
        years = (matched["expiry"] - pd.to_datetime(matched["timestamp"], unit="ms", utc=True)).dt.total_seconds()
        years = years / (config["year_basis_days"] * 86400)
        observed = matched["iv"]
        forward = matched["underlying_price"]
        rate = rate_at_trade(cache / "fred.parquet", matched, config["rate_series"])
        alternatives = [
            ("premium_times_forward", forward, 0), ("premium_times_index", matched["index_price"], 0),
            ("premium_times_index_discounted_DTB3", matched["index_price"], rate),
        ]
        for convention, conversion, discount_rate in alternatives:
            calculated = invert_black76(matched["price"] * conversion, forward, matched["strike"],
                                        years, discount_rate, matched["option_type"] == "C") * 100
            errors = abs(calculated - observed)
            for currency, window in groups:
                mask = ((currency == "all") | (matched["currency"] == currency))
                mask &= ((window == "all") | (matched["window"] == window))
                available = mask & forward.notna()
                valid = mask & errors.notna()
                total, with_iv = group_totals[currency, window]
                ticker_count, invertible = int(available.sum()), int(valid.sum())
                passes = int((valid & (errors < threshold)).sum())
                records.append(dict(
                    date=source_day, currency=currency, window=window, tape_source=tape_source,
                    ticker_match=stratum, convention=convention, total_tape_trades=total,
                    tape_iv_trades=with_iv, matched_native_forward=ticker_count, inverted=invertible,
                    matches=passes, fraction_full_day_sample=passes / total if total else np.nan,
                    fraction_given_ticker_match=passes / ticker_count if ticker_count else np.nan,
                    target_passed_all_trades=bool(total and passes / total >= target),
                    target_passed_given_ticker=bool(ticker_count and passes / ticker_count >= target),
                    same_timestamp=int((available & (ages == 0)).sum()),
                    ticker_prior=int((available & (ages < 0)).sum()),
                    ticker_later=int((available & (ages > 0)).sum()),
                    median_abs_age_ms=ages[available].abs().median(),
                    p95_abs_age_ms=ages[available].abs().quantile(0.95),
                    median_capture_latency_ms=capture_lag[available].median(),
                    median_abs_error_pp=errors[valid].median(),
                    p95_abs_error_pp=errors[valid].quantile(0.95),
                ))
    return pd.DataFrame(records)


def write_csv(rows: pd.DataFrame, output: Path) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
        path = Path(file.name)
        try:
            rows.to_csv(file, index=False)
            file.close()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)


@contextmanager
def cache_read_lock(data_dir: Path):
    path = data_dir / "raw" / "deribit" / ".cache.lock"
    lock_context = path.open("a") if path.parent.exists() else nullcontext()
    with lock_context as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_SH)
        yield


def audit(data_dir: Path, output: Path, config_path: Path, *, allow_partial: bool = False) -> None:
    with cache_read_lock(data_dir):
        audit_cache(data_dir / "cache", output, config_path, allow_partial=allow_partial)


def audit_cache(cache: Path, output: Path, config_path: Path, *, allow_partial: bool) -> None:
    coverage = json.loads((cache / "deribit_coverage.json").read_text())
    if not coverage["complete"] and not allow_partial:
        raise ValueError("The Deribit cache is partial. Use --allow-partial for a provisional audit.")
    config = yaml.safe_load(config_path.read_text())["sample"]
    trades = cache / "deribit_trades.parquet"
    options = pd.read_parquet(trades, columns=OPTION_FIELDS, filters=[("kind", "==", "option")])
    summary = mechanics_summary(trades)
    options_summary = summary.loc[summary["kind"] == "option"].copy()
    options_summary["quarterly_rows"] = options_summary["rows"] * options_summary["is_quarterly"]
    shares = options_summary.groupby(["currency", "date", "window", "settlement"], observed=True)[
        ["rows", "quarterly_rows"]
    ].sum().reset_index()
    shares["quarterly_fraction"] = shares["quarterly_rows"] / shares["rows"]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(summary, output / "data_audit.csv")
    write_csv(shares, output / "quarterly_share.csv")
    write_csv(moneyness_distribution(options), output / "moneyness_distribution.csv")
    write_csv(pd.DataFrame(coverage["trades"]["windows"]), output / "archive_coverage.csv")
    arbitration = iv_audit(trades, cache / "fred.parquet", options, config)
    write_csv(arbitration, output / "iv_conventions.csv")
    native_ticker_samples = sorted(cache.glob("deribit_native_ticker_*_coverage.json"))
    if native_ticker_samples:
        native = pd.concat([
            native_ticker_iv_audit(cache, options, config, json.loads(metadata.read_text()))
            for metadata in native_ticker_samples
        ], ignore_index=True)
        write_csv(native, output / "native_ticker_iv.csv")
    all_inverse = arbitration.loc[arbitration["population"] == "all_inverse"].iloc[0]
    print(f"Recorded {len(options):,} option fills. Best available IV reconstruction: "
          f"{all_inverse['matches']:,}/{all_inverse['venue_iv_available']:,} "
          f"({all_inverse['match_fraction']:.2%} of trades with venue IV, "
          f"{all_inverse['match_fraction_all_trades']:.2%} of all inverse option trades), "
          f"{all_inverse['forward']} / {all_inverse['convention']}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results/data_audit"))
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    audit(args.data_dir, args.results, args.config, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
