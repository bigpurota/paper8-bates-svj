from datetime import date
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from src.data_deribit import describe_instrument, milliseconds, trade_batches
from src.data_fred import parse_series
from src.panel import invert_black76


def test_pagination_replays_the_page_boundary():
    day = date(2026, 12, 2)
    start = milliseconds(day, 14)

    class Exchange:
        def get(self, base, method, params, archive):
            if params["start_timestamp"] == start:
                records = [(start, "a"), (start + 1, "b")]
                has_more = True
            else:
                assert params["start_timestamp"] == start + 1
                records = [(start + 1, "b"), (start + 1, "c"), (start + 2, "d")]
                has_more = False
            return dict(trades=[dict(timestamp=ts, trade_id=tid) for ts, tid in records],
                        has_more=has_more)

    pages = trade_batches(Exchange(), Path("."), "BTC", "option", day, (14, 17), 3)
    ids = [row["trade_id"] for page in pages for row in page]
    assert ids == ["a", "b", "b", "c", "d"]


def test_pagination_refuses_truncated_millisecond():
    cutoff = milliseconds(date(2026, 12, 2), 14)

    class OverfullExchange:
        def get(self, base, method, params, archive):
            return dict(trades=[dict(timestamp=cutoff, trade_id="a")], has_more=True)

    with pytest.raises(RuntimeError, match="Too many trades at one millisecond"):
        list(trade_batches(OverfullExchange(), Path("."), "BTC", "option",
                           date(2026, 12, 2), (14, 17), 1, interval=(cutoff, cutoff)))


def test_quarterly_and_linear_instrument_metadata():
    meta = describe_instrument("BTC-27MAR26-90000-C")
    assert meta["expiry"].isoformat() == "2026-03-27T08:00:00+00:00"
    assert meta["strike"] == 90000
    assert meta["option_type"] == "C"
    assert meta["is_quarterly"] and meta["settlement"] == "inverse"
    assert describe_instrument("BTC-20MAR26")["is_quarterly"] is False
    assert describe_instrument("ETH_USDC-25DEC26-1500d5-P")["strike"] == 1500.5
    assert describe_instrument("ETH_USDC-PERPETUAL")["expiry"] is None


def test_deribit_published_inverse_formula_roundtrip():
    spot, strike, forward = 65000.0, np.array([63000.0, 66000.0]), 67500.0
    years, sigma = 86 / 365, np.array([0.57, 0.63])
    rate = np.log(forward / spot) / years
    calls = np.array([True, False])
    sign = np.where(calls, 1, -1)
    d1 = (np.log(spot / strike) + (rate + sigma ** 2 / 2) * years) / (sigma * np.sqrt(years))
    d2 = d1 - sigma * np.sqrt(years)
    trade_price_coin = sign * (spot * ndtr(sign * d1) -
                               strike * np.exp(-rate * years) * ndtr(sign * d2)) / spot

    converted = trade_price_coin * forward
    np.testing.assert_allclose(invert_black76(converted, forward, strike, years, 0, calls),
                               sigma, atol=1e-8, rtol=0)


def test_inversion_outside_arbitrage_bounds():
    iv = invert_black76([4.99, 5, 95], 100, 95, 1, 0, [True, True, False])
    assert np.isnan(iv[0]) and iv[1] == 0 and np.isnan(iv[2])


def test_fred_retains_missing_observations():
    rows = parse_series(b"observation_date,DTB3\n2026-11-25,3.8\n2026-11-26,.\n", "DTB3")
    assert rows == [(date(2026, 11, 25), 3.8), (date(2026, 11, 26), None)]
    with pytest.raises(ValueError):
        parse_series(b"observation_date,OTHER\n2026-11-25,3.8\n", "DTB3")
