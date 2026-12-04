from math import erf

import numpy as np
import pandas as pd
import pytest

from src.oos_hedge import (
    MODELS, WEEK, _hedge_face, _pair_legs, _report, inverse_future_pnl,
)
from src.pricing import BatesParams


def option(timestamp, strike=100_000, premium=.08):
    stamp = pd.Timestamp(timestamp, tz="UTC")
    return {"date": stamp.normalize(), "expiry": pd.Timestamp("2025-03-28 08:00", tz="UTC"),
            "instrument_name": f"BTC-28MAR25-{strike}-C", "option_type": "C", "strike": strike,
            "timestamp_utc": stamp, "price": premium}


def future(timestamp, price, instrument="BTC-28MAR25"):
    row = option(timestamp)
    return {key: row[key] for key in ("date", "expiry", "timestamp_utc")} | {
        "price": price, "instrument_name": instrument,
    }


def test_hedge_pairs_first_next_week_exit_and_strict_futures_sequence():
    entry = pd.DataFrame([option("2025-01-08 14:02")])
    exits = pd.DataFrame([option("2025-01-15 14:05", premium=.07), option("2025-01-15 14:06", premium=.4),
                          option("2025-01-22 14:00", premium=.5)])
    trades = pd.DataFrame([future("2025-01-08 14:01", 100_000), future("2025-01-08 14:02", 110_000),
                           future("2025-01-08 14:03", 100_100), future("2025-01-15 14:04", 101_000),
                           future("2025-01-15 14:05", 102_000), future("2025-01-15 14:06", 103_000)])
    row = _pair_legs(entry, exits, trades, pd.Timedelta(minutes=5)).iloc[0]
    assert row.both_futures
    assert row.exit_date - row.date == WEEK
    assert row.exit_price == .07
    assert row.decision_future_price == 100_000
    assert row.entry_future_price == 100_100
    assert row.exit_future_price == 103_000
    assert row.prior_future_age_s == row.entry_future_lag_s == row.exit_future_lag_s == 60
    trades.loc[trades["price"].eq(103_000), "instrument_name"] = "OTHER"
    assert not _pair_legs(entry, exits, trades, pd.Timedelta(minutes=5)).iloc[0].both_futures


def test_coin_delta_times_inverse_futures_cancels_small_move():
    row = pd.DataFrame({"decision_future_price": [100_000.], "index_price": [100_000.],
                        "strike": [100_000.], "maturity": [.15], "rate": [0.], "is_call": [True]})
    face = _hedge_face(row, .49, BatesParams())[0]
    assert face < 0
    assert inverse_future_pnl(100, 100, 200) == pytest.approx(.5)
    assert face == pytest.approx(-100_000 * .5 * (1 - erf(.5 * np.sqrt(.49*.15/2))), rel=1e-5)


def test_u2_uses_exact_preceding_week_and_rejects_early_hedge(monkeypatch):
    cutoff = pd.Timestamp("2025-01-01 17:00", tz="UTC")
    dates = pd.to_datetime(["2025-01-08", "2025-01-15", "2025-01-22"], utc=True)
    price = pd.DataFrame({"date": dates})
    pairs = pd.DataFrame({"date": dates, "both_futures": True, "price": .08, "exit_price": .12,
                          "entry_future_price": 100., "exit_future_price": 130., "expiry": dates[-1] + WEEK,
                          "timestamp_utc": dates + pd.Timedelta(hours=14),
                          "exit_timestamp_utc": dates + WEEK + pd.Timedelta(hours=14),
                          "entry_future_at": dates + pd.Timedelta(hours=14, minutes=1),
                          "exit_future_at": dates + WEEK + pd.Timedelta(hours=14, minutes=1),
                          "prior_future_age_s": 60., "entry_future_lag_s": 60., "exit_future_lag_s": 60.})
    fits = {date: {"status": "ok", "fits": [{"model": m, "variance": v, "params": {"alpha": 0., "beta": 0.}}
                                              for m in MODELS]}
            for date, v in ((dates[0]-WEEK, .1), (dates[1], .2), (dates[2], .3))}
    seen = []

    def prices(rows, models, tick):
        seen.extend((rows.date.iloc[0], row["variance"]) for row in models)
        return {name: np.zeros((len(rows), 2)) for name in MODELS}, len(rows)

    monkeypatch.setattr("src.oos_hedge._price_errors", prices)
    monkeypatch.setattr("src.oos_hedge._hedge_face", lambda r, *args: np.zeros(len(r)))
    sample = {"end_date": "2025-01-22", "filters": {"tick_underlying": .0001}, "primary_window": ["14:00", "17:00"]}
    _, hedges, coverage = _report(price, pairs, fits, sample, cutoff)
    assert seen == [(dates[0], .1)] * 3 + [(dates[2], .2)] * 3
    assert coverage["hedge_pairs_compared"].tolist() == [1, 0, 1]
    assert hedges.pairs.eq(2).all()
    pairs.loc[0, "timestamp_utc"] = cutoff
    with pytest.raises(ValueError, match="estimation inputs"):
        _report(price, pairs, fits, sample, cutoff)
