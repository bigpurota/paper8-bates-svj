"""Run the frozen Deribit forward diagnostics on a verified WP0 cache snapshot."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import panel
from .data_deribit import trade_schema
from .historical_design import (
    AVAILABILITY_FILE, COVERAGE_FILE, FIELDS_BY_YEAR_FILE, HISTORICAL_READY, archive_coverage, historical, market_cache,
    write_coverage,
)

PRIMARY = "inverse_premium_undiscounted_black76_over_forward"
NATIVE_DESIGN = Path("docs/preregistration/native_evidence.yaml")
CONVENTIONS = {
    PRIMARY: (True, False),
    "inverse_premium_undiscounted_black76_over_index": (False, False),
    "inverse_premium_discounted_black76_over_forward": (True, True),
    "inverse_premium_discounted_black76_over_index": (False, True),
}
BUCKET = ["currency", "date", "expiry", "utc_minute"]
CONTRACT = ["currency", "date", "window", "expiry"]
EVENT_IDS = ["combo_trade_id", "block_trade_id", "block_rfq_id"]
REFERENCES = {
    "crossfit": "crossfit_forward",
    "synchronous_mark": "future_mark",
    "synchronous_trade": "future_trade",
    "native_forward": "native_forward",
    "synchronous_mark_latest_tie": "future_mark_latest",
    "synchronous_mark_median_at_timestamp": "future_mark_median",
    "synchronous_mark_at_most_1s": "future_mark_1s",
    "synchronous_mark_exact": "future_mark_exact",
}
REQUIRED_CHECKS = ["call_put", "crossfit", "synchronous_mark"]


def imply_forward(premium_coin, strike, years, iv_pct, is_call, *,
                  index_price, rate=0.0, divide_by_forward=True):
    """Invert a coin premium at exchange IV (percent). Return a USD forward.

    In strike units x=F/K, the Black call is increasing and put decreasing,
    both before and after division by F. An out-of-range premium has no root.
    Population IV stays in percent until this conversion to annualized decimals.
    """
    premium, strike, years, vol, calls, index, rate = np.broadcast_arrays(
        np.asarray(premium_coin, float), np.asarray(strike, float), np.asarray(years, float),
        np.asarray(iv_pct, float) / 100, np.asarray(is_call, bool),
        np.asarray(index_price, float), np.asarray(rate, float),
    )
    result = np.full(premium.shape, np.nan)
    valid = (np.isfinite(premium) & (premium > 0) & np.isfinite(strike) & (strike > 0)
             & np.isfinite(years) & (years > 0) & np.isfinite(vol) & (vol >= 0)
             & np.isfinite(rate))
    if not divide_by_forward:
        valid &= np.isfinite(index) & (index > 0)
    p, k, t, v, c, s, r = (array[valid] for array in (premium, strike, years, vol, calls, index, rate))
    target = p if divide_by_forward else p * (s / k)
    sign = np.where(c, 1, -1)
    # The put's limiting value in strike units is the discounted strike.
    # For normalized calls the limit is the discount factor; both are strict.
    finite_upper = c if divide_by_forward else ~c
    bound = np.exp(-r * t)
    possible = np.isfinite(target) & (~finite_upper | (target < bound))

    def objective(log_x):
        price = panel.black76(np.exp(-log_x), t, v, r, c)
        if not divide_by_forward:
            price *= np.exp(log_x)
        return sign * (price - target)

    lo = np.full_like(target, -32.0)
    hi = np.full_like(target, 32.0)
    bracketed = possible & (objective(lo) < 0) & (objective(hi) > 0)
    for _ in range(52):
        mid = (lo + hi) / 2
        below = objective(mid) < 0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    result[valid] = np.where(bracketed, k * np.exp((lo + hi) / 2), np.nan)
    return result


def _text(values):
    return values.astype("string").str.strip().replace("", pd.NA)


def parent_units(options):
    """Resolve shared event IDs transitively, even when a row has two IDs."""
    links = {}

    def root(key):
        while key in links:
            if links[key] in links:
                links[key] = links[links[key]]
            key = links[key]
        return key

    ids = options.reindex(columns=["trade_id", "combo_id", *EVENT_IDS]).apply(_text)
    token_lists = []
    for currency, (trade_id, combo_name, *parents) in zip(
        options["currency"], ids.itertuples(index=False, name=None), strict=True,
    ):
        keys = [(currency, f"{name}:{value}") for name, value in zip(EVENT_IDS, parents, strict=True)
                if pd.notna(value)]
        # A combo instrument name identifies a strategy, not an execution.
        if not keys and pd.isna(combo_name) and pd.notna(trade_id):
            keys = [(currency, f"trade_id:{trade_id}")]
        token_lists.append(keys[0] if keys and pd.notna(trade_id) else None)
        for other in keys[1:]:
            first, second = sorted((root(keys[0]), root(other)))
            if first != second:
                links[second] = first
    return pd.Series([root(key)[1] if key else None for key in token_lists],
                     index=options.index, dtype="string", name="parent_id")


def crossfit(options, implied, min_peers):
    """One median forward per other event, followed by a median across events."""
    result = pd.DataFrame({"crossfit_forward": np.nan, "peer_parents": 0}, index=options.index)
    for _, minute in options.assign(implied=implied).groupby(BUCKET, sort=False, observed=True):
        known = minute.dropna(subset=["parent_id"])
        medians = known.dropna(subset=["implied"]).groupby("parent_id")["implied"].median()
        medians = medians.sort_values(kind="stable")
        position = medians.index.get_indexer(known["parent_id"])
        present = position >= 0
        n = len(medians)
        count = n - present.astype(int)
        result.loc[known.index, "peer_parents"] = count
        values = medians.to_numpy()
        if n >= min_peers:
            forecasts = np.full(len(known), np.median(values))
            if n > 1:
                lo, hi = (n - 2) // 2, (n - 1) // 2
                forecasts[present] = (values[lo + (position[present] <= lo)]
                                      + values[hi + (position[present] <= hi)]) / 2
            result.loc[known.index, "crossfit_forward"] = np.where(count >= min_peers, forecasts, np.nan)
    return result


def _positive(values):
    return values.where(np.isfinite(values) & (values > 0))


def _prepare_options(options, currencies, sample):
    rows = options.copy()
    rows["date"] = pd.to_datetime(rows["date"], utc=True)
    rows["expiry"] = pd.to_datetime(rows["expiry"], utc=True)
    rows["timestamp_utc"] = pd.to_datetime(rows["timestamp"], unit="ms", utc=True)
    rows["utc_minute"] = rows["timestamp_utc"].dt.floor("min")
    rows["days"] = (rows["expiry"] - rows["timestamp_utc"]).dt.total_seconds() / 86400
    rows["parent_id"] = parent_units(rows)
    rows["parent_type"] = np.select(
        [rows["parent_id"].str.startswith("block_").fillna(False),
         rows["parent_id"].str.startswith("combo_").fillna(False), rows["parent_id"].notna()],
        ["block", "combo", "outright"], default="unknown",
    )
    ids = rows.loc[_text(rows["trade_id"]).notna(), ["currency", "trade_id"]]
    if ids.duplicated().any():
        raise ValueError("Duplicate option trade ID within a currency in the WP0 cache")
    windows = pd.Series(False, index=rows.index)
    for name in ("primary", "robustness"):
        opening, closing = sample[f"{name}_window"]
        elapsed = rows["timestamp_utc"] - rows["date"]
        windows |= (rows["window"].eq(_window_label(sample[f"{name}_window"]))
                    & elapsed.ge(pd.Timedelta(f"{opening}:00"))
                    & elapsed.lt(pd.Timedelta(f"{closing}:00")))
    maturity = sample["maturities"]
    dates = pd.date_range(sample["start_date"], sample["end_date"], freq="W-WED", tz="UTC")
    select = (rows["date"].isin(dates) & windows & rows["currency"].isin(currencies)
              & rows["settlement"].eq("inverse") & rows["is_quarterly"].eq(True)
              & rows["days"].gt(maturity["min_days_exclusive"])
              & rows["days"].le(maturity["max_days_inclusive"]))
    rows = rows.loc[select].reset_index(drop=True)
    rows["years"] = rows["days"] / sample["year_basis_days"]
    rows["maturity_stratum"] = np.where(rows["days"].le(maturity["group_split_days_inclusive"]),
                                       "short", "long")
    rows["is_call"] = rows["option_type"].eq("C")
    rows["eligible"] = (rows["option_type"].isin(["C", "P"]) & _positive(rows["price"]).notna()
                        & _positive(rows["strike"]).notna() & np.isfinite(rows["iv"])
                        & (rows["iv"] >= 0))
    return rows


def _window_label(window):
    return "-".join(hour.split(":")[0] for hour in window)


def _archived_windows(coverage):
    return {(row["date"], row["currency"], row["window"], row["kind"]): row["archived"]
            for row in coverage.get("trades", {}).get("windows", [])}


def match_futures(options, futures, max_seconds):
    """Match one actual futures trade; preserve both fields of the selected print.

    At equal distance choose the earlier timestamp. At equal timestamp choose
    smallest sequence number and then trade ID. Also report two tie sensitivities.
    """
    fields = ["timestamp", "trade_seq", "trade_id", "instrument_name", "price", "mark_price"]
    future = futures.dropna(subset=["timestamp", *CONTRACT]).sort_values(fields[:3], kind="stable").copy()
    if future.empty or options.empty:
        return pd.DataFrame(dict(
            future_timestamp=np.nan, future_trade_id=pd.Series(dtype="str"),
            future_instrument=pd.Series(dtype="str"), future_trade=np.nan, future_mark=np.nan,
            future_print_count=np.nan, future_mark_median=np.nan, future_time_tie=False,
            future_lag_ms=np.nan, future_mark_latest=np.nan, future_mark_1s=np.nan, future_mark_exact=np.nan,
        ), index=options.index)
    future["price"] = _positive(future["price"])
    future["mark_price"] = _positive(future["mark_price"])
    groups = future.groupby([*CONTRACT, "timestamp"], sort=False, observed=True)
    future["future_print_count"] = groups["timestamp"].transform("size")
    future["future_mark_median"] = groups["mark_price"].transform("median")
    last = groups.tail(1).set_index([*CONTRACT, "timestamp"])["mark_price"]
    first = groups.head(1).join(last.rename("last_mark"), on=[*CONTRACT, "timestamp"])
    first = first.rename(columns={"timestamp": "future_timestamp", "price": "future_trade",
                                 "mark_price": "future_mark", "trade_id": "future_trade_id",
                                 "instrument_name": "future_instrument"})
    first = first.drop(columns=["trade_seq"]).sort_values("future_timestamp")
    first["future_timestamp"] = first["future_timestamp"].astype("int64")
    targets = options[[*CONTRACT, "timestamp"]].assign(row=np.arange(len(options))).sort_values("timestamp")
    targets["timestamp"] = targets["timestamp"].astype("int64")
    before, after = (
        pd.merge_asof(targets, first, left_on="timestamp", right_on="future_timestamp", by=CONTRACT,
                      direction=direction, tolerance=round(max_seconds * 1000))
        for direction in ("backward", "forward")
    )
    lag_before = before["timestamp"] - before["future_timestamp"]
    lag_after = after["future_timestamp"] - after["timestamp"]
    prefer_after = lag_after.notna() & (lag_after < lag_before.fillna(np.inf))
    pick = before.where(~prefer_after, after)
    distance_tie = lag_after.eq(lag_before) & lag_after.gt(0)
    pick["future_time_tie"] = distance_tie
    pick["future_lag_ms"] = pick["future_timestamp"] - pick["timestamp"]
    pick["future_mark_latest"] = after["last_mark"].where(distance_tie, pick["last_mark"])
    pick["future_mark_1s"] = pick["future_mark"].where(pick["future_lag_ms"].abs().le(1000))
    pick["future_mark_exact"] = pick["future_mark"].where(pick["future_lag_ms"].eq(0))
    pick = pick.sort_values("row").drop(columns=["row", "last_mark", "timestamp", *CONTRACT])
    return pick.set_axis(options.index)


def match_native_tickers(options, ticks):
    """Match contemporaneous option tickers by instrument and exact index quote."""
    keys = ["instrument_name", "index_price"]
    src = ticks.dropna(subset=["timestamp", *keys]).copy()
    if src.empty or options.empty:
        return pd.DataFrame(dict(native_ticker_exact=np.nan, native_ticker_10ms=np.nan,
                                 native_ticker_1s=np.nan, native_ticker_lag_ms=np.nan,
                                 native_ticker_ambiguous=False), index=options.index)
    src["underlying_price"] = _positive(src["underlying_price"])
    groups = src.groupby([*keys, "timestamp"], observed=True)["underlying_price"]
    src = groups.agg(forward="first", distinct="nunique").reset_index()
    # Conflicting same-ms observations cannot establish an exact native value.
    src["forward"] = src["forward"].where(src["distinct"].eq(1))
    src = src.rename(columns={"timestamp": "native_timestamp"}).sort_values("native_timestamp")
    targets = options[[*keys, "timestamp"]].dropna(subset=keys).sort_values("timestamp")
    matched = pd.merge_asof(
        targets, src, left_on="timestamp", right_on="native_timestamp", by=keys,
        tolerance=1000, direction="nearest",
    ).set_axis(targets.index).reindex(options.index)
    lag = matched["native_timestamp"] - matched["timestamp"]
    absolute_lag = lag.abs()
    return pd.DataFrame({
        "native_ticker_exact": matched["forward"].where(absolute_lag.eq(0)),
        "native_ticker_10ms": matched["forward"].where(absolute_lag.le(10)),
        "native_ticker_1s": matched["forward"],
        "native_ticker_lag_ms": lag,
        "native_ticker_ambiguous": matched["distinct"].gt(1),
    }, index=options.index)


def compare_sides(options, implied, convention, limit_bp, *, outright_only=False):
    """Compare call and put medians within each UTC minute and expiry."""
    selected = options["eligible"]
    if outright_only:
        selected = selected & options["parent_type"].eq("outright")
    columns = ["window", *BUCKET, "option_type"]
    rows = options.assign(implied=implied).loc[selected]
    sides = rows.groupby(columns, observed=True).agg(
        trades=("trade_id", "size"), parents=("parent_id", "nunique"), median_f=("implied", "median"),
    ).unstack("option_type").reindex(
        columns=pd.MultiIndex.from_product([["trades", "parents", "median_f"], ["C", "P"]]),
    )
    sides.columns = [f"{name}_{side.lower()}" for name, side in sides.columns]
    sides = sides.reset_index()
    sides["eligible"] = sides["trades_c"].notna() & sides["trades_p"].notna()
    sides["covered"] = sides["median_f_c"].notna() & sides["median_f_p"].notna()
    c, p = sides["median_f_c"], sides["median_f_p"]
    sides["error"] = 1e4 * (c - p).abs() / ((c + p) / 2)
    sides["matches"] = sides["covered"] & sides["error"].le(limit_bp)
    sides["inverted"] = sides["covered"]
    sides["convention"] = convention
    sides["check"] = "call_put_outright" if outright_only else "call_put"
    return sides


def _reference_check(options, forward, cutoff_pp):
    reconstructed = panel.invert_black76(
        options["price"] * forward, forward, options["strike"], options["years"], 0, options["is_call"],
    ) * 100
    error_iv_pp = abs(reconstructed - options["iv"])
    error_forward_bp = 1e4 * abs(options["implied_forward_primary"] / forward - 1)
    covered = options["eligible"] & forward.notna()
    inverted = covered & np.isfinite(error_iv_pp)
    # Black is increasing in volatility. Test the strict cutoff in price space
    # to avoid classifying a boundary trade by the IV solver's stopping error.
    strike_ratio = options["strike"] / forward
    low_iv = (options["iv"] - cutoff_pp) / 100
    high_iv = (options["iv"] + cutoff_pp) / 100
    lower = panel.black76(strike_ratio, options["years"], low_iv.clip(lower=0), 0, options["is_call"])
    upper = panel.black76(strike_ratio, options["years"], high_iv, 0, options["is_call"])
    above_low = low_iv.lt(0) | options["price"].gt(lower)
    matches = inverted & above_low & options["price"].lt(upper)
    return pd.DataFrame({
        "eligible": options["eligible"], "covered": covered, "inverted": inverted,
        "matches": matches, "error": error_iv_pp.where(inverted),
        "error_forward_bp": error_forward_bp.where(covered),
    }, index=options.index)


def _cluster_interval(rows, seed):
    counts = rows.groupby("date", observed=True)[["covered", "matches"]].sum()
    counts = counts.loc[counts["covered"].gt(0)].to_numpy()
    if len(counts) < 2:
        return np.nan, np.nan
    draws = np.random.default_rng(seed).integers(len(counts), size=(2000, len(counts)))
    samples = counts[draws].sum(axis=1)
    return np.quantile(samples[:, 1] / samples[:, 0], [0.025, 0.975])


def _summary(rows, threshold, sufficiency, seed=None):
    n_eligible = int(rows["eligible"].sum())
    covered_rows = rows.loc[rows["covered"]]
    covered = len(covered_rows)
    matches = int(rows["matches"].sum())
    wednesdays = covered_rows["date"].nunique()
    rate = matches / covered if covered else np.nan
    sufficient = (wednesdays >= sufficiency["min_distinct_wednesdays_per_check"]
                  and covered >= sufficiency["min_observations_per_check"])
    status = ("pass" if rate >= threshold else "fail") if sufficient else "inconclusive"
    error = rows["error"].dropna()
    fwd_error = rows.get("error_forward_bp", pd.Series(dtype=float)).dropna()
    lo, hi = _cluster_interval(rows, seed) if seed is not None else (np.nan, np.nan)
    has_parents = "parent_id" in rows
    result = dict(
        total=len(rows), eligible=n_eligible, covered=covered, inverted=int(rows["inverted"].sum()),
        matches=matches, coverage=covered / n_eligible if n_eligible else np.nan,
        match_rate=rate, match_fraction_all_eligible=matches / n_eligible if n_eligible else np.nan,
        wednesdays=wednesdays, threshold=threshold, status=status,
        wednesday_cluster_ci_low=lo, wednesday_cluster_ci_high=hi,
        median_error=error.median() if len(error) else np.nan,
        p95_error=error.quantile(.95) if len(error) else np.nan,
        median_abs_forward_error_bp=fwd_error.median() if len(fwd_error) else np.nan,
        p95_abs_forward_error_bp=fwd_error.quantile(.95) if len(fwd_error) else np.nan,
    )
    if has_parents:
        eligible_parents = rows.loc[rows["eligible"], "parent_id"].nunique()
        covered_parents = covered_rows["parent_id"].nunique()
        result.update(
            eligible_parents=eligible_parents, covered_parents=covered_parents,
            parent_coverage=covered_parents / eligible_parents if eligible_parents else np.nan,
            parent_weighted_match_rate=covered_rows.groupby("parent_id")["matches"].mean().mean(),
        )
    return result


def _threshold(amendment, check):
    if check.startswith("call_put"):
        return amendment["call_put"]["required_fraction_of_paired_minutes"]
    if check == "crossfit":
        return amendment["crossfit"]["required_match_fraction"]
    return amendment["synchronous"]["required_match_fraction"]


def _partition_reports(tables, sample, currencies, amendment, native_design, coverage, seed):
    checks, daily, strata = [], [], []
    days = pd.date_range(sample["start_date"], sample["end_date"], freq="W-WED", tz="UTC")
    windows = [_window_label(sample[f"{name}_window"]) for name in ("primary", "robustness")]
    archive_windows = _archived_windows(coverage)
    for (check, convention), table in tables.items():
        threshold = _threshold(amendment, check)
        n_min = amendment["sufficiency"]
        native_exact = check == "native_exact"
        native_dates = set(native_design["eligible_dates"])
        if native_exact:
            threshold = native_design["min_match_fraction_each_date"]
            n_min = dict(min_distinct_wednesdays_per_check=1,
                         min_observations_per_check=native_design["min_covered_each_date"])
        error_unit = "bp" if check.startswith("call_put") else "iv_percentage_points"
        parts = table.groupby(["currency", "window"], sort=False, observed=True)
        for currency in currencies:
            for window in windows:
                rows = parts.get_group((currency, window)) if (currency, window) in parts.groups else table.iloc[:0]
                key = dict(currency=currency, window=window, check=check, convention=convention,
                           error_unit=error_unit)
                overall = {**key, **_summary(rows, threshold, n_min, seed)}
                observed_days = dict(tuple(rows.groupby("date", sort=False, observed=True)))
                native_statuses = []
                for day in days:
                    date = day.date().isoformat()
                    archived = {f"{kind}_window_archived": archive_windows.get((date, currency, window, kind))
                                for kind in ("option", "future")}
                    date_rows = observed_days.get(day, rows.iloc[:0])
                    by_date = _summary(date_rows, threshold, n_min)
                    daily.append({**key, "date": date, **archived, **by_date})
                    if native_exact and date in native_dates:
                        native_statuses.append(by_date["status"])
                if native_exact:
                    sufficient = len(native_statuses) == len(native_dates) and "inconclusive" not in native_statuses
                    overall["status"] = (("pass" if all(status == "pass" for status in native_statuses) else "fail")
                                         if sufficient else "inconclusive")
                checks.append(overall)
                for dimension in ("expiry", "option_type", "parent_type", "maturity_stratum", "match_stratum",
                                  "future_tie_stratum", "native_source_day", "native_lag_direction",
                                  "moneyness_stratum", "tape_source"):
                    if dimension in rows.columns:
                        for value, group in rows.groupby(dimension, dropna=False, observed=True):
                            strata.append({**key, "stratum": dimension, "value": value,
                                           **_summary(group, threshold, n_min)})
    checks = pd.DataFrame(checks)
    strata = pd.DataFrame(strata, columns=["currency", "window", "check", "convention", "error_unit",
                                          "stratum", "value", *checks.columns[5:]])
    return checks, pd.DataFrame(daily), strata


def _attach_native(options, tickers, ticker_days, source):
    rows = options.join(match_native_tickers(options, tickers))
    rows["native_forward"] = _positive(rows.get("underlying_price", pd.Series(np.nan, index=rows.index)))
    rows["native_exact"] = rows["native_ticker_exact"]
    rows["native_source_day"] = rows["date"].dt.date.map(str).isin(ticker_days) | rows["native_forward"].notna()
    rows["tape_source"] = source
    lag = rows["native_ticker_lag_ms"]
    rows["native_lag_direction"] = np.select([lag.lt(0), lag.eq(0), lag.gt(0)],
                                             ["prior", "exact", "later"], default="unmatched")
    log_ki = np.log(_positive(rows["strike"]) / _positive(rows["index_price"]))
    rows["moneyness_stratum"] = pd.cut(log_ki, [-np.inf, -.02, .02, np.inf],
                                       labels=["below_minus_0.02", "within_0.02", "above_0.02"])
    return rows


def build_reports(options, futures, tickers, rates, config, amendment, native_design, coverage,
                  ticker_days=(), native_tape=None):
    """Build trade, minute, per-stratum and date reports from one set of inputs."""
    sample = config["sample"]
    currencies = [sample["primary_currency"], sample["robustness_currency"]]
    options = options.assign(rate=rates)
    trades = _prepare_options(options, currencies, sample)
    futures = futures.loc[futures["settlement"].eq("inverse") & futures["is_quarterly"].eq(True)].copy()
    futures["date"] = pd.to_datetime(futures["date"], utc=True)
    futures["expiry"] = pd.to_datetime(futures["expiry"], utc=True)
    fields = [*CONTRACT, "timestamp", "trade_seq", "trade_id", "instrument_name", "price", "mark_price"]
    sync = match_futures(trades, futures[fields], amendment["synchronous"]["max_abs_seconds"])
    historical_run = historical(config)
    source = "official_deribit_archive"
    if historical_run:
        sources = {(row["date"], row["currency"], row["window"]): row.get("source")
                   for row in coverage.get("trades", {}).get("windows", ()) if row["kind"] == "option"}
        trade_windows = trades[["date", "currency", "window"]].assign(date=trades["date"].dt.strftime("%Y-%m-%d"))
        source = pd.Series(pd.MultiIndex.from_frame(trade_windows).map(sources.get), index=trades.index)
        source = source.fillna("unknown_cache_source")
    trades = _attach_native(trades.join(sync), tickers, ticker_days, source)
    replay = trades.iloc[:0].copy()
    if native_tape is not None and not native_tape.empty:
        # Replay provides underlying ticks for dates the official archive may
        # not have reached. Use it only for uncovered option windows and only
        # for the native diagnostics. Event IDs are unavailable in that replay.
        archived = _archived_windows(coverage)
        if historical_run:
            # A partial historical archive can already contain the same prints.
            archived.update({(*key, "option"): True for key in trade_windows.drop_duplicates().itertuples(index=False, name=None)})
        keep = [not archived.get((str(date), currency, window, "option"), False)
                for date, currency, window in native_tape[["date", "currency", "window"]].itertuples(index=False)]
        replay = _prepare_options(native_tape.loc[keep].assign(combo_id="unavailable"), currencies, sample)
        replay = _attach_native(replay, tickers, ticker_days, "exchange_tape_via_tardis")
        replay["implied_forward_primary"] = imply_forward(
            replay["price"].where(replay["eligible"]), replay["strike"], replay["years"], replay["iv"],
            replay["is_call"], index_price=replay["index_price"],
        )
    lag_ms = trades["future_lag_ms"].abs()
    trades["match_stratum"] = np.select(
        [lag_ms.eq(0), lag_ms.le(1000), lag_ms.notna()], ["exact", "at_most_1s", "over_1s_within_cutoff"],
        default="unmatched",
    )
    trades["future_tie_stratum"] = np.select(
        [trades["future_timestamp"].isna(), trades["future_time_tie"], trades["future_print_count"].gt(1)],
        ["unmatched", "equal_distance", "same_timestamp"], default="no_tie",
    )
    gap_bp = amendment["call_put"]["max_side_median_gap_bp"]
    minutes = []
    conventions = {}
    for convention, (divide_by_forward, discounted) in CONVENTIONS.items():
        implied = imply_forward(
            trades["price"].where(trades["eligible"]), trades["strike"], trades["years"], trades["iv"],
            trades["is_call"], index_price=trades["index_price"],
            rate=trades["rate"] if discounted else 0, divide_by_forward=divide_by_forward,
        )
        trades[f"implied_{convention}"] = implied
        diagnostics = compare_sides(trades, implied, convention, gap_bp)
        conventions[("call_put", convention)] = diagnostics
        minutes.append(diagnostics)
    trades["implied_forward_primary"] = trades[f"implied_{PRIMARY}"]
    primary = trades["implied_forward_primary"]
    outright = compare_sides(trades, primary, PRIMARY, gap_bp, outright_only=True)
    minutes.append(outright)
    conventions[("call_put_outright", PRIMARY)] = outright
    trades = trades.join(crossfit(trades, primary, amendment["crossfit"]["min_peer_count"]))
    pp = amendment["iv_error_pp_exclusive"]
    ref_keys = ["currency", "window", "date", "expiry", "parent_id", "option_type", "parent_type",
                "maturity_stratum", "tape_source", "native_source_day", "native_lag_direction", "moneyness_stratum"]
    native = {check: check for check in ("native_exact", "native_ticker_10ms", "native_ticker_1s")}
    for check, reference in (REFERENCES | native).items():
        report = _reference_check(trades, trades[reference], pp)
        trades[f"iv_error_pp_{check}"] = report["error"]
        if check == "native_exact" and historical_run:
            trades["iv_match_native_exact"] = report["matches"]
        combined = trades[[*ref_keys, "match_stratum", "future_tie_stratum"]].join(report)
        if check in native and len(replay):
            replay_report = _reference_check(replay, replay[reference], pp)
            replay[f"iv_error_pp_{check}"] = replay_report["error"]
            combined = pd.concat([combined, replay[ref_keys].join(replay_report)], ignore_index=True)
        if check in native:
            combined = combined.loc[combined["date"].dt.date.map(str).isin(native_design["eligible_dates"])]
        conventions[(check, PRIMARY)] = combined
    checks, daily, strata = _partition_reports(conventions, sample, currencies, amendment, native_design,
                                              coverage, config["seed"])
    return trades, pd.concat(minutes, ignore_index=True), checks, daily, strata, replay


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def _copy_input(source, snapshot, hashes, name=None):
    target = snapshot / (name or source.name)
    if source.is_file():
        shutil.copyfile(source, target)
        hashes[target.name] = _sha256(target)
    else:
        hashes[target.name] = None
    return target


def _verify_cache_hash(name, declared, inputs):
    if declared and inputs[name] and inputs[name] != declared:
        raise ValueError(f"Snapshot failed SHA-256 verification for {name}; WP0 may be refreshing its cache")


def _snapshot_native(cache, snapshot, inputs):
    legacy = cache / "deribit_native_ticker_coverage.json"
    manifests = sorted(cache.glob("deribit_native_ticker_*_coverage.json"))
    if not manifests:
        manifests = [legacy]
    samples = []
    for path in manifests:
        metadata = _json(_copy_input(path, snapshot, inputs))
        if not metadata:
            inputs.setdefault("deribit_native_ticker.parquet", None)
            continue
        metadata = dict(metadata)
        metadata.setdefault("file", "deribit_native_ticker.parquet")
        for item in (metadata, metadata.get("native_tape") or {}):
            name, sha256 = item.get("file"), item.get("sha256")
            if name and sha256:
                if Path(name).name != name or not name.startswith("deribit_native_"):
                    raise ValueError(f"Unexpected native cache filename in {path.name}")
                _copy_input(cache / name, snapshot, inputs)
                _verify_cache_hash(name, sha256, inputs)
        samples.append(metadata)
    return samples


def _verified_snapshot(parent, cache, config_path, amendment_path, native_design_path):
    """Copy inputs before reading; reject mixed generations of a cache and sidecar."""
    inputs = {}
    _copy_input(config_path, parent, inputs, "config.yaml")
    _copy_input(amendment_path, parent, inputs, "forward_amendment.yaml")
    _copy_input(native_design_path, parent, inputs, "native_evidence.yaml")
    for name in ("deribit_coverage.json", "deribit_trades.parquet", "fred_coverage.json", "fred.parquet"):
        _copy_input(cache / name, parent, inputs)
    if historical(yaml.safe_load((parent / "config.yaml").read_text())):
        _copy_input(cache / AVAILABILITY_FILE, parent, inputs)
    deribit = _json(parent / "deribit_coverage.json")
    fred = _json(parent / "fred_coverage.json")
    native = _snapshot_native(cache, parent, inputs)
    _verify_cache_hash("deribit_trades.parquet", deribit.get("trades", {}).get("sha256"), inputs)
    _verify_cache_hash("fred.parquet", fred.get("cache_sha256"), inputs)
    return inputs, deribit, native


def _read_trades(path):
    option_columns = list(dict.fromkeys([*panel.OPTION_FIELDS, "instrument_name", "block_rfq_id"]))
    future_columns = [*CONTRACT, "timestamp", "trade_seq", "trade_id", "instrument_name", "price",
                      "mark_price", "is_quarterly", "settlement"]
    if not path.exists():
        empty = trade_schema().empty_table().to_pandas()
        return empty.reindex(columns=option_columns), empty.reindex(columns=future_columns)
    columns = pq.read_schema(path).names
    option_columns.extend(name for name in ("underlying_price",) if name in columns)
    return (
        pd.read_parquet(path, columns=option_columns, filters=[("kind", "==", "option")]),
        pd.read_parquet(path, columns=future_columns, filters=[("kind", "==", "future"),
                        ("settlement", "==", "inverse"), ("is_quarterly", "==", True)]),
    )


def _empty_tickers():
    return pd.DataFrame({"instrument_name": pd.Series(dtype="str"), "index_price": pd.Series(dtype=float),
                         "underlying_price": pd.Series(dtype=float), "timestamp": pd.Series(dtype="int64")})


def _original_audit(path, fred, options, sample):
    if options.empty:
        return pd.DataFrame({"audit": ["original"], "population": ["all_inverse"],
                             "forward": [None], "convention": [None], "total_trades": [0],
                             "venue_iv_available": [0], "forward_available": [0], "inverted": [0],
                             "matches": [0], "match_fraction": [np.nan], "match_fraction_all_trades": [np.nan],
                             "match_fraction_given_inversion": [np.nan], "median_abs_error_pp": [np.nan],
                             "p95_abs_error_pp": [np.nan], "target_passed": [False], "status": ["inconclusive"]})
    original = panel.iv_audit(path, fred, options, sample)
    original.insert(0, "audit", "original")
    original["status"] = np.select(
        [original["venue_iv_available"].eq(0), original["target_passed"]],
        ["inconclusive", "pass"], default="fail",
    )
    return original


def _decision(checks, sample, run_status):
    main = checks.loc[checks["currency"].eq(sample["primary_currency"])
                      & checks["window"].eq(_window_label(sample["primary_window"]))
                      & checks["convention"].eq(PRIMARY)].set_index("check")
    statuses = main.loc[[*REQUIRED_CHECKS, "native_exact"], "status"].to_dict()
    native = statuses["native_exact"]
    proxies = [statuses[check] for check in REQUIRED_CHECKS]
    if native != "inconclusive":
        decision = "supported" if native == "pass" else "not_supported"
        basis = "native_exact"
    else:
        decision = "supported" if all(status == "pass" for status in proxies) else (
            "inconclusive" if "inconclusive" in proxies else "not_supported"
        )
        basis = "preregistered_proxies"
    return dict(decision=decision if run_status == "complete" or run_status in HISTORICAL_READY else "inconclusive",
                sample_decision=decision, decision_basis=basis, checks=statuses)


def _full_archive(coverage, inputs, sample):
    trade_meta = coverage.get("trades", {})
    if not coverage.get("complete") or not inputs["deribit_trades.parquet"] or not trade_meta.get("sha256"):
        return False
    archived = {key for key, available in _archived_windows(coverage).items() if available}
    dates = pd.date_range(sample["start_date"], sample["end_date"], freq="W-WED").date
    expected = {(day.isoformat(), sample[f"{market}_currency"], _window_label(sample[f"{window}_window"]), kind)
                for day in dates for market in ("primary", "robustness") for window in ("primary", "robustness")
                for kind in ("option", "future")}
    return expected.issubset(archived)


def _read_native(snapshot, inputs, samples):
    columns = ["instrument_name", "index_price", "timestamp", "underlying_price"]
    tickers, tapes, days = [], [], []
    for sample in samples:
        for item, frames, fields in [(sample, tickers, columns), (sample.get("native_tape") or {}, tapes, None)]:
            name = item.get("file")
            if not name or not item.get("sha256") or not inputs.get(name):
                continue
            frame = pd.read_parquet(snapshot / name, columns=fields)
            if "rows" in item and item["rows"] != len(frame):
                raise ValueError(f"Row count in {name} does not match the native coverage manifest")
            trade_dates = pd.to_datetime(frame["timestamp"], unit="ms", utc=True).dt.date.astype(str)
            if not trade_dates.eq(sample["date"]).all():
                raise ValueError(f"Unexpected dates in {name}")
            frames.append(frame)
        if inputs.get(sample["file"]):
            days.append(sample["date"])
    tickers = pd.concat(tickers, ignore_index=True) if tickers else _empty_tickers()
    tape = pd.concat(tapes, ignore_index=True) if tapes else None
    return tickers, sorted(set(days)), tape


def _validate_design(config, amendment, native_design):
    sample = config["sample"]
    if (amendment["primary_convention"] != PRIMARY or amendment["bucket"] != BUCKET
            or amendment["primary_window_utc"] != sample["primary_window"]
            or amendment["synchronous"]["scale_index_between_timestamps"]
            or amendment["original_audit_threshold"] != sample["iv_audit"]["min_matching_fraction_inclusive"]
            or amendment["iv_error_pp_exclusive"] != sample["iv_audit"]["max_abs_error_percentage_points_exclusive"]
            or native_design["iv_error_pp_exclusive"] != amendment["iv_error_pp_exclusive"]
            or not native_design["eligible_dates"]
            or len(set(native_design["eligible_dates"])) != len(native_design["eligible_dates"])):
        raise ValueError("Config disagrees with the frozen forward diagnostic design")


def _check_existing_report(target, run_id):
    manifest = _json(target / "manifest.json")
    files = manifest.get("output_sha256", {})
    required = {"checks.csv", "checks_by_date.csv", "checks_by_stratum.csv", "data_audit.csv",
                "minute_forwards.parquet", "trade_forwards.parquet"}
    if "archive_coverage" in manifest:
        required.update({COVERAGE_FILE, FIELDS_BY_YEAR_FILE})
    if (manifest.get("run_id") != run_id or not required.issubset(files) or not all(
        (target / name).is_file() and _sha256(target / name) == digest for name, digest in files.items()
    )):
        raise FileExistsError(f"Choose a fresh report directory: {target}")


def _historical_fields_by_year(trades, coverage_rows):
    coverage = pd.DataFrame(coverage_rows)
    coverage["year"] = coverage["date"].str[:4].astype(int)
    keys = ["year", "currency", "window"]
    coverage = coverage.loc[coverage["kind"].eq("option")].assign(
        archived=lambda frame: frame["status"].str.startswith("archived"),
        sequence_gaps=lambda frame: frame["status"].eq("archived_with_sequence_gaps"),
        documented_unavailable=lambda frame: frame["status"].eq("documented_unavailable"),
        unverified=lambda frame: frame["status"].eq("unverified"),
    )
    coverage = coverage.groupby(keys).agg(option_windows_scheduled=("status", "size"),
                                           option_windows_archived=("archived", "sum"),
                                           option_windows_with_sequence_gaps=("sequence_gaps", "sum"),
                                           option_windows_unavailable=("documented_unavailable", "sum"),
                                           option_windows_unverified=("unverified", "sum"))
    observed = trades.assign(year=trades["date"].dt.year, iv_present=np.isfinite(trades["iv"]),
                             index_present=_positive(trades["index_price"]).notna(),
                             synchronous_mark_present=_positive(trades["future_mark"]).notna(),
                             crossfit_present=_positive(trades["crossfit_forward"]).notna(),
                             venue_forward_present=_positive(trades["native_forward"]).notna(),
                             native_ticker_present=_positive(trades["native_exact"]).notna(),
                             native_ticker_verified=trades["iv_error_pp_native_exact"].notna())
    observed = observed.groupby(keys).agg(
        candidate_trades=("iv_present", "size"), trades_with_iv=("iv_present", "sum"),
        trades_with_index=("index_present", "sum"), trades_with_synchronous_mark=("synchronous_mark_present", "sum"),
        trades_with_crossfit_forward=("crossfit_present", "sum"), trades_with_venue_forward=("venue_forward_present", "sum"),
        trades_with_native_ticker=("native_ticker_present", "sum"), trades_compared_to_native_ticker=("native_ticker_verified", "sum"),
        trades_agreeing_with_native_ticker=("iv_match_native_exact", "sum"),
    )
    return coverage.join(observed).fillna(0).astype(int).reset_index()


def run(cache, config_path, amendment_path, output=None, *, allow_partial=False, native_design_path=NATIVE_DESIGN):
    """Publish a whole, immutable report directory in one atomic rename."""
    destination = output.parent if output else Path("results/forward_audit")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".forward-audit-", dir=destination) as temp:
        temp = Path(temp)
        snapshot = temp / "input"
        snapshot.mkdir()
        inputs, coverage, native_meta = _verified_snapshot(snapshot, cache, config_path, amendment_path,
                                                            native_design_path)
        config = yaml.safe_load((snapshot / "config.yaml").read_text())
        amendment = yaml.safe_load((snapshot / "forward_amendment.yaml").read_text())
        native_design = yaml.safe_load((snapshot / "native_evidence.yaml").read_text())
        _validate_design(config, amendment, native_design)
        sample = config["sample"]
        trades_path = snapshot / "deribit_trades.parquet"
        trade_meta = coverage.get("trades", {})
        if trades_path.exists() and "rows" in trade_meta and pq.ParquetFile(trades_path).metadata.num_rows != trade_meta["rows"]:
            raise ValueError("Trade row count does not match the coverage manifest")
        full = _full_archive(coverage, inputs, sample)
        run_status = "complete" if full else "preliminary"
        code = {path.name: _sha256(path) for path in (Path(__file__), Path(panel.__file__))}
        archive_counts = None
        if historical(config):
            availability = _json(snapshot / AVAILABILITY_FILE) if inputs[AVAILABILITY_FILE] else None
            run_status, archive_counts, archive_rows = archive_coverage(
                sample, coverage, availability, config_sha256=inputs["config.yaml"],
                deribit_coverage_sha256=inputs["deribit_coverage.json"],
            )
            if not inputs["deribit_trades.parquet"] or not trade_meta.get("sha256"):
                run_status = "preliminary"
            code["historical_design.py"] = _sha256(Path(__file__).with_name("historical_design.py"))
        if run_status == "preliminary" and not allow_partial:
            raise ValueError("The Deribit cache has unverified coverage. Use --allow-partial for a preliminary report.")
        run_id = hashlib.sha256(json.dumps([inputs, code], sort_keys=True).encode()).hexdigest()
        target = output or destination / f"{run_status}-{run_id[:16]}"
        if target.exists():
            _check_existing_report(target, run_id)
            return target

        options, futures = _read_trades(trades_path)
        fred = snapshot / "fred.parquet"
        if not fred.exists():
            # Keep WP0's undiscounted original rows available without a rate cache.
            schema = pa.schema([("series", pa.string()), ("date", pa.date32()), ("value", pa.float64())])
            pq.write_table(schema.empty_table(), fred)
        rates = panel.rate_at_trade(fred, options, sample["rate_series"]) if not options.empty else np.array([])
        tickers, ticker_days, native_tape = _read_native(snapshot, inputs, native_meta)
        tables = build_reports(options, futures, tickers, rates, config, amendment, native_design,
                               coverage, ticker_days, native_tape)
        rows, minutes, checks, daily, strata, replay = tables
        original = _original_audit(trades_path, fred, options, sample)

        report = temp / "report"
        report.mkdir()
        for name, frame in [("data_audit", original), ("checks", checks), ("checks_by_date", daily),
                            ("checks_by_stratum", strata)]:
            frame.insert(0, "run_status", run_status)
            frame.to_csv(report / f"{name}.csv", index=False)
        rows.to_parquet(report / "trade_forwards.parquet", index=False)
        minutes.to_parquet(report / "minute_forwards.parquet", index=False)
        if len(replay):
            replay.to_parquet(report / "native_ticker_replay.parquet", index=False)
        if archive_counts is not None:
            write_coverage(report / COVERAGE_FILE, archive_rows)
            _historical_fields_by_year(rows, archive_rows).to_csv(
                report / FIELDS_BY_YEAR_FILE, index=False,
            )
        manifest = dict(
            schema_version=1, run_status=run_status, run_id=run_id,
            input_sha256=inputs, code_sha256=code, native_ticker_days=list(ticker_days),
            native_required_dates=native_design["eligible_dates"],
            units=dict(price="coin", strike="USD", forward="USD", iv="annualized percent",
                       iv_error="percentage points", relative_forward_error="basis points",
                       timestamp="Unix UTC milliseconds", maturity=f"ACT/{sample['year_basis_days']}"),
            archived_windows=trade_meta.get("archived_windows", 0),
            expected_windows=trade_meta.get("expected_windows", 0),
            archive_rows=trade_meta.get("rows"),
            output_sha256={path.name: _sha256(path) for path in sorted(report.iterdir())},
            **_decision(checks, sample, run_status),
        )
        if archive_counts is not None:
            manifest.update(archive_coverage=archive_counts, archived_windows=archive_counts["archived_windows"],
                            expected_windows=archive_counts["expected_windows"], sample_design=config["historical"]["design"])
        (report / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        try:
            report.rename(target)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # A second audit of this snapshot may already have published it.
            _check_existing_report(target, run_id)
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--amendment", type=Path, default=Path("docs/preregistration/forward_amendment.yaml"))
    parser.add_argument("--native-evidence", type=Path, default=NATIVE_DESIGN)
    parser.add_argument("--output", "--out-dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if historical(config):
        from .run_analysis import verify_preregistration
        verify_preregistration(args.config.resolve(), Path(__file__).resolve().parents[1])
    cache = market_cache(Path.cwd(), config, args.cache)
    path = run(cache, args.config, args.amendment, args.output, allow_partial=args.allow_partial,
               native_design_path=args.native_evidence)
    result = _json(path / "manifest.json")
    print(f"{path}: {result['run_status']}; decision={result['decision']}; "
          f"decision on available sample={result['sample_decision']}")


if __name__ == "__main__":
    main()
