"""Build the preregistered WP4 option-trade panel from the WP0 cache."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


_IMPL = Path(__file__).resolve().parents[1]
_MEDIAN = "window_median_future_to_index_same_expiry"
_NEAREST = "nearest_future_trade_same_expiry"
_FORWARD_KEYS = ["date", "expiry"]  # Each call selects one currency and window.
_TRADE_COLUMNS = {
    "currency", "kind", "date", "window", "expiry", "timestamp_utc",
    "strike", "option_type", "is_quarterly", "settlement", "price", "index_price", "iv",
}
_COMBO_COLUMNS = ("combo_id", "combo_trade_id")
_TRADE_METADATA = {*_COMBO_COLUMNS, "trade_id", "trade_seq", "instrument_name",
                   "block_trade_id", "block_rfq_id"}
_DELIVERY_TIME = pd.Timedelta(hours=8)
_DTB3_TENOR_DAYS = 91
ForwardProvider = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class AnalysisPanel:
    """Eligible trades, first-failure counts and counts by scheduled UTC date."""

    panel: pd.DataFrame
    audit: pd.DataFrame
    coverage: pd.DataFrame
    sigma_atm: float | None
    calibration_n: int | None  # None when the config supplies a frozen value.


def _utc(values):
    return pd.to_datetime(values, format="mixed", errors="coerce", utc=True).astype("datetime64[ns, UTC]")


def _number(values):
    return pd.to_numeric(values, errors="coerce").astype(float)


def _require_columns(frame, columns, name):
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {', '.join(sorted(missing))}")


def _rates(fred, scheduled_days, sample):
    """Use a 91-day discount factor and an ACT/365 continuous yield.

    H.15 posts the preceding business day's DTB3 at 16:15 New York time,
    after both Deribit windows. Without release timestamps, the next day
    with a valid DTB3 observation is a conservative proxy for release day.
    A missing intervening observation can delay, but cannot hasten, use.
    """
    _require_columns(fred, {"series", "date", "value"}, "FRED")
    if sample["rate_series"] != "DTB3" or sample["rate_compounding"] != "continuous":
        raise ValueError("The analytical panel requires continuous rates from DTB3")
    quotes = fred.loc[fred["series"].eq("DTB3"), ["date", "value"]].copy()
    quotes["rate_date"] = _utc(quotes["date"]).dt.normalize()
    quotes["dtb3_discount_pct"] = _number(quotes["value"])
    quotes = quotes[["rate_date", "dtb3_discount_pct"]].drop_duplicates(ignore_index=True)
    discount_loss = quotes["dtb3_discount_pct"] / 100 * _DTB3_TENOR_DAYS / 360
    valid = quotes["rate_date"].dt.day_of_week.lt(5) & np.isfinite(discount_loss) & discount_loss.lt(1)
    quotes = quotes.loc[valid].copy()
    if quotes["rate_date"].duplicated().any():
        raise ValueError("Conflicting DTB3 values for the same observation date")
    quotes["rate"] = -np.log1p(-discount_loss.loc[quotes.index]) * sample["year_basis_days"] / _DTB3_TENOR_DAYS
    quotes = quotes.sort_values("rate_date")
    quotes["rate_available_date"] = quotes["rate_date"].shift(-1)
    return pd.merge_asof(
        scheduled_days.to_frame(index=False, name="date"),
        quotes.dropna(subset=["rate_available_date"]),
        left_on="date", right_on="rate_available_date", allow_exact_matches=False,
    )


def _contract_mask(rows, sample):
    expiry = rows["expiry"]
    day = expiry.dt.normalize()
    maturities = sample["maturities"]
    if maturities["expiry_rule"] != "last_friday":
        raise ValueError("The quarterly expiry rule must be last_friday")
    return (
        rows["settlement"].eq("inverse")
        & rows["is_quarterly"].eq(True)
        & expiry.eq(day + _DELIVERY_TIME)
        & day.dt.month.isin(maturities["quarterly_months"])
        & day.dt.day_of_week.eq(4)
        & (day + pd.Timedelta(days=7)).dt.month.ne(day.dt.month)
    )


def _attach_forward(options, futures, method, max_match_minutes):
    if callable(method) or method == _MEDIAN:
        if callable(method):
            forward = method(options)
            if not isinstance(forward, pd.Series) or not forward.index.equals(options.index):
                raise ValueError("An option forward provider must return a Series aligned to eligible trades")
            options["forward"] = _number(forward)
        else:
            basis = (futures["price"] / futures["index_price"]).groupby(
                [futures[key] for key in _FORWARD_KEYS]
            ).median().rename("basis")
            options = options.join(basis, on=_FORWARD_KEYS)
            options["forward"] = options["index_price"] * options.pop("basis")
        options["future_match_at"] = pd.Series(
            pd.NaT, index=options.index, dtype=options["timestamp_utc"].dtype,
        )
    else:
        # merge_asof uses the earlier timestamp if both sides are equally close.
        prices = futures.rename(columns={"timestamp_utc": "future_match_at", "price": "forward"})
        prices = prices[[*_FORWARD_KEYS, "future_match_at", "forward"]]
        options = pd.merge_asof(
            options.sort_values("timestamp_utc", kind="stable"),
            prices.sort_values("future_match_at", kind="stable"),
            left_on="timestamp_utc", right_on="future_match_at", by=_FORWARD_KEYS,
            direction="nearest", tolerance=pd.Timedelta(minutes=max_match_minutes),
        )
    options["forward_basis"] = options["forward"] / options["index_price"]
    return options


def _audit_entry(stage, before, after, input_count):
    dropped = before - after
    return {
        "stage": stage, "n_before": before, "n_dropped": dropped, "n_after": after,
        "share_dropped_input": dropped / input_count if input_count else 0.0,
        "share_dropped_before": dropped / before if before else 0.0,
    }


def _window_label(sample, window):
    if window not in ("primary", "robustness"):
        raise ValueError(f"Unknown preregistered window: {window}")
    opening, closing = sample[f"{window}_window"]
    return f"{opening[:2]}-{closing[:2]}"


def _eligible_options(trades, rates, sample, currency, window, method):
    opening, closing = sample[f"{window}_window"]
    label = _window_label(sample, window)
    open_offset = pd.Timedelta(f"{opening}:00")
    close_offset = pd.Timedelta(f"{closing}:00")
    selected = trades["currency"].eq(currency) & trades["window"].eq(label)
    rows = trades.loc[selected & trades["kind"].isin(["option", "future"])].copy()
    rows["date"] = _utc(rows["date"]).dt.normalize()
    rows["timestamp_utc"] = _utc(rows["timestamp_utc"])
    rows["expiry"] = _utc(rows["expiry"])
    # WP0 may store the instrument expiry as a calendar date.
    day = rows["expiry"].dt.normalize()
    rows["expiry"] = rows["expiry"].mask(rows["expiry"].eq(day), day + _DELIVERY_TIME)
    for column in ("price", "index_price", "strike", "iv"):
        rows[column] = _number(rows[column])

    scheduled = rows["date"].isin(rates["date"])
    in_window = (
        rows["timestamp_utc"].ge(rows["date"] + open_offset)
        & rows["timestamp_utc"].lt(rows["date"] + close_offset)
    )
    valid_contract = _contract_mask(rows, sample)
    length = (rows["expiry"] - rows["timestamp_utc"]).dt.total_seconds() / 86_400
    maturities = sample["maturities"]
    filters = sample["filters"]
    outright = pd.Series(True, index=rows.index)
    if filters["exclude_combo_legs"]:
        for column in _COMBO_COLUMNS:
            if column in rows:
                outright &= rows[column].isna() | rows[column].eq("")
    usable_prices = np.isfinite(rows["price"]) & np.isfinite(rows["index_price"]) & (rows["index_price"] > 0)
    futures = rows.loc[
        rows["kind"].eq("future") & scheduled & in_window & valid_contract & outright
        & usable_prices & (rows["price"] > 0) & (length > 0)
    ]
    options = rows.loc[rows["kind"].eq("option")].assign(maturity_days=length)
    input_count = len(options)
    audit = []

    def keep(stage, mask):
        nonlocal options
        before = len(options)
        options = options.loc[mask].copy()
        audit.append(_audit_entry(stage, before, len(options), input_count))

    keep("outside_schedule", scheduled)
    keep("outside_window_or_invalid_timestamp", in_window)
    options_in_window = options.groupby("date").size()
    keep("ineligible_contract", valid_contract)
    keep("outside_maturity", options["maturity_days"].gt(maturities["min_days_exclusive"])
         & options["maturity_days"].le(maturities["max_days_inclusive"]))
    keep("combo_leg", outright)
    keep("invalid_trade_fields", usable_prices & np.isfinite(rows["strike"]) & rows["strike"].gt(0)
         & rows["option_type"].isin(["C", "P"]))
    tick = filters["tick_underlying"]
    keep("premium_at_or_below_tick_threshold", options["price"] > tick * filters["min_premium_ticks_exclusive"])
    options = _attach_forward(options, futures, method, sample["forward"]["max_match_minutes"])
    keep("missing_forward", np.isfinite(options["forward"]) & options["forward"].gt(0))
    options = options.merge(rates, on="date", how="left", validate="many_to_one")
    keep("missing_rate", options["rate"].notna())

    options["maturity"] = options["maturity_days"] / sample["year_basis_days"]
    options["strike_over_forward"] = options["strike"] / options["forward"]
    options["is_call"] = options["option_type"].eq("C")
    options["premium_over_forward"] = options["price"] / options["forward_basis"]
    options["normalized_tick"] = tick / options["forward_basis"]
    discount = np.exp(-options["rate"] * options["maturity"])
    strike_ratio = options["strike_over_forward"]
    is_call = options["is_call"]
    lower = discount * np.maximum(np.where(is_call, 1 - strike_ratio, strike_ratio - 1), 0)
    upper = discount * np.where(is_call, 1, strike_ratio)
    premium = options["premium_over_forward"]
    excess = np.maximum(lower - premium, premium - upper)
    tolerance = options["normalized_tick"] * filters["max_arbitrage_violation_ticks_inclusive"]
    # Floating-point subtraction at an exact tick can round up by a few ULPs.
    slack = 8 * np.finfo(float).eps * np.maximum(1, upper)
    keep("arbitrage_violation", np.isfinite(premium) & np.isfinite(excess) & (excess <= tolerance + slack))

    options["log_strike_over_forward"] = np.log(options["strike_over_forward"])
    iv = options["iv"] / 100
    options["iv_decimal"] = iv.where(np.isfinite(iv) & (iv > 0))
    # A two-sided nearest match is final only after the remaining tolerance
    # elapses or the window ends. Window medians always need the entire window.
    ready = options["date"] + close_offset
    if method == _NEAREST:
        cutoff = options["timestamp_utc"] + pd.Timedelta(minutes=sample["forward"]["max_match_minutes"])
        ready = ready.where(ready <= cutoff, cutoff)
    options["available_at"] = ready

    coverage = rates.set_index("date")[["rate_date", "rate_available_date"]].copy()
    coverage["n_options_in_window"] = options_in_window.reindex(coverage.index, fill_value=0)
    coverage["n_futures_for_forward"] = futures.groupby("date").size().reindex(coverage.index, fill_value=0)
    coverage["n_eligible_before_moneyness"] = options.groupby("date").size().reindex(coverage.index, fill_value=0)
    return options, audit, coverage


def _calibrate(options, design):
    cutoff = pd.Timestamp(design["final_wednesday_inclusive"], tz="UTC")
    near_atm = options["log_strike_over_forward"].abs().le(design["near_atm_max_abs_log_strike_over_forward"])
    first_half = options["date"].le(cutoff)
    iv = options.loc[first_half & near_atm, "iv_decimal"].dropna()
    return (float(iv.mean()) if len(iv) else None), len(iv)


def build_analysis_panel(
    trades: pd.DataFrame,
    fred: pd.DataFrame,
    config: Mapping,
    *,
    currency: str | None = None,
    window: str = "primary",
    forward_method: str | ForwardProvider | None = None,
) -> AnalysisPanel:
    """Return trade rows, staged losses, scheduled-day coverage and ATM scale.

    ``config`` is the parsed preregistration. The default is BTC, the primary
    window and its window median. ``window='robustness'`` changes only the
    time window. Pass the configured nearest-trade method to vary the forward
    separately, or a provider taking eligible option rows and returning a
    forward Series aligned to their index. Each currency uses the same
    primary-window ATM scale across variants. The full-window median and a
    two-sided nearest match are for retrospective inference. For out-of-sample
    use, honor ``available_at``.
    """
    sample = config["sample"]
    currency = sample["primary_currency"] if currency is None else currency
    if currency not in (sample["primary_currency"], sample["robustness_currency"]):
        raise ValueError(f"Unknown preregistered currency: {currency}")
    method = sample["forward"]["primary"] if forward_method is None else forward_method
    if (method not in (_MEDIAN, _NEAREST) and not callable(method)) or sample["forward"]["primary"] != _MEDIAN:
        raise ValueError(f"Unsupported forward method: {method}")
    if sample["timezone"] != "UTC" or not sample["window_end_exclusive"]:
        raise ValueError("The analytical panel requires UTC and exclusive window ends")
    _require_columns(trades, _TRADE_COLUMNS, "Trades")
    trades = trades.reset_index(drop=True)
    days = pd.date_range(sample["start_date"], sample["end_date"], freq="D", tz="UTC", unit="ns")
    rates = _rates(fred, days[days.day_name() == sample["weekday"]], sample)
    options, audit, coverage = _eligible_options(trades, rates, sample, currency, window, method)

    moneyness = sample["moneyness"]
    calibration = moneyness["sigma_atm_calibration"]
    sigma = moneyness["sigma_atm"]
    calibration_n = None
    if sigma is None:
        reference = options
        if window != "primary" or method != _MEDIAN:
            reference, _, _ = _eligible_options(trades, rates, sample, currency, "primary", _MEDIAN)
        sigma, calibration_n = _calibrate(reference, calibration)
    else:
        sigma = float(sigma[currency] if isinstance(sigma, Mapping) else sigma)
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Frozen sigma_atm must be finite and positive")

    before = len(options)
    if sigma is None:
        options = options.iloc[:0].assign(m=pd.Series(dtype=float))
        audit.append(_audit_entry("missing_sigma_atm", before, 0, audit[0]["n_before"]))
        before = 0
    else:
        options["m"] = options["log_strike_over_forward"] / (sigma * np.sqrt(options["maturity"]))
        options = options.loc[options["m"].abs().le(moneyness["max_abs"])].copy()
        audit.append(_audit_entry("missing_sigma_atm", before, before, audit[0]["n_before"]))
    audit.append(_audit_entry("outside_moneyness", before, len(options), audit[0]["n_before"]))
    edges = np.asarray(moneyness["bin_edges"], dtype=float)
    options["moneyness_bin"] = np.searchsorted(edges, options["m"], side="right")
    options["long_maturity"] = options["maturity_days"].gt(sample["maturities"]["group_split_days_inclusive"])
    num_bins = len(edges) + 1
    options["group_id"] = options["moneyness_bin"] + num_bins * (
        options["long_maturity"].astype(int) + 2 * (~options["is_call"]).astype(int)
    )
    calibration_close = pd.Timedelta(f"{sample['primary_window'][1]}:00")
    sigma_ready = pd.Timestamp(calibration["final_wednesday_inclusive"], tz="UTC") + calibration_close
    options["available_at"] = options["available_at"].clip(lower=sigma_ready)
    by_day = options.groupby("date")["iv_decimal"]
    coverage["n_retained"] = by_day.size().reindex(coverage.index, fill_value=0)
    coverage["n_retained_with_iv"] = by_day.count().reindex(coverage.index, fill_value=0)
    options = options.sort_values("timestamp_utc", kind="stable").reset_index(drop=True)
    return AnalysisPanel(options, pd.DataFrame(audit), coverage.reset_index(), sigma, calibration_n)


def load_analysis_panel(
    cache_dir: str | Path = _IMPL / "data" / "cache",
    config_path: str | Path = _IMPL / "config.yaml",
    *,
    currency: str | None = None,
    window: str = "primary",
    forward_method: str | ForwardProvider | None = None,
) -> AnalysisPanel:
    """Read the local WP0 trades and FRED parquet files; do not write to the cache."""
    cache_dir = Path(cache_dir)
    with Path(config_path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    sample = config["sample"]
    currency = sample["primary_currency"] if currency is None else currency
    labels = {_window_label(sample, window)}
    if sample["moneyness"]["sigma_atm"] is None:
        labels.add(_window_label(sample, "primary"))
    path = cache_dir / "deribit_trades.parquet"
    metadata = _TRADE_METADATA.intersection(pq.read_schema(path).names)
    scope = [("currency", "==", currency), ("window", "in", sorted(labels))]
    trades = pd.read_parquet(path, columns=sorted(_TRADE_COLUMNS | metadata), filters=[
        [*scope, ("kind", "==", "option")],
        [*scope, ("kind", "==", "future"), ("settlement", "==", "inverse"), ("is_quarterly", "==", True)],
    ])
    fred = pd.read_parquet(cache_dir / "fred.parquet", filters=[("series", "==", sample["rate_series"])])
    return build_analysis_panel(trades, fred, config, currency=currency, window=window, forward_method=forward_method)
