"""Audit the archived trade panel and test the venue's inverse-option IV convention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import ndtr

GROUPS = ["currency", "date", "window", "expiry"]
OPTION_FIELDS = [
    *GROUPS, "trade_id", "timestamp", "price", "iv", "index_price", "strike", "option_type",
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
    options = options.loc[(options["settlement"] == "inverse") & options["expiry"].notna()].copy()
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
                    match_fraction_given_inversion=matches / n_valid if n_valid else np.nan,
                    median_abs_error_pp=np.median(errors[valid]) if n_valid else np.nan,
                    p95_abs_error_pp=np.quantile(errors[valid], 0.95) if n_valid else np.nan,
                    target_passed=bool(ratio >= target),
                ))
    return pd.DataFrame(records).sort_values(["population", "match_fraction"], ascending=[True, False])


def audit(data_dir: Path, output: Path, config_path: Path, *, allow_partial: bool = False) -> None:
    cache = data_dir / "cache"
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
    summary.to_csv(output / "data_audit.csv", index=False)
    shares.to_csv(output / "quarterly_share.csv", index=False)
    moneyness_distribution(options).to_csv(output / "moneyness_distribution.csv", index=False)
    pd.DataFrame(coverage["trades"]["windows"]).to_csv(output / "archive_coverage.csv", index=False)
    arbitration = iv_audit(trades, cache / "fred.parquet", options, config)
    arbitration.to_csv(output / "iv_conventions.csv", index=False)
    all_inverse = arbitration.loc[arbitration["population"] == "all_inverse"].iloc[0]
    print(f"Recorded {len(options):,} option fills. Best available IV reconstruction: "
          f"{all_inverse['matches']:,}/{all_inverse['venue_iv_available']:,} "
          f"({all_inverse['match_fraction']:.2%}), "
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
