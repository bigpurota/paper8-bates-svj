import numpy as np
import pandas as pd
from scipy.special import roots_legendre
import yaml

from src.moments import central, convex_call_strip, DESIGN, market_strip, parity_basis, strike_quadrature
from src.panel import black76


def test_log_moment_replication_of_wide_black_smile():
    t, vol = .3, .65
    u, weights = roots_legendre(24)
    x, multipliers = strike_quadrature(np.linspace(-4, 4, 33), u, weights)
    black = black76(np.exp(x), t, vol, 0, x >= 0)
    actual = central(multipliers @ black)
    np.testing.assert_allclose(actual, [t * vol**2, 0, 0], atol=2e-10)


def test_finite_support_understates_recovered_variance_in_black_reference():
    t, vol = .25, .6
    x = np.linspace(-.6, .6, 13)
    trades = pd.DataFrame(dict(strike=np.exp(x) * 100, option_type=np.where(x >= 0, "C", "P"),
                               log_m=x, iv=vol, t=t))
    design = yaml.safe_load(DESIGN.read_bytes())
    result = market_strip(trades, design, 365, *roots_legendre(16))
    assert result["status"] == "ok" and result["wide_support"]
    assert result["call_strip_convex_monotone"]
    assert 0 < result["market_variance"] < t * vol**2
    np.testing.assert_allclose(result["flat_iv_variance"], t * vol**2, atol=1e-12)


def test_price_space_sensitivity_obeys_static_bounds_and_convexity():
    strikes = np.array([.5, .82, .9, 1., 1.1, 1.26, 1.6])
    calls = np.array([.56, .28, .12, .07, .11, .01, .012])
    repaired = convex_call_strip(strikes, calls)
    slopes = np.diff(repaired) / np.diff(strikes)
    assert np.all(repaired >= np.maximum(1 - strikes, 0) - 1e-14)
    assert np.all(repaired <= 1 + 1e-14)
    assert np.all((-1 - 1e-14 <= slopes) & (slopes <= 1e-14))
    assert np.all(np.diff(slopes) >= -1e-14)


def test_cash_parity_recovers_same_basis_from_two_strikes_and_rejects_thin_support():
    when = pd.Timestamp("2025-01-01 15:00:00", tz="UTC")
    forward, index, discount = 102., 100., .99
    rows = []
    for strike in (95., 105.):
        for side in ("C", "P"):
            premium = 5. + (discount * (forward - strike) if side == "C" else 0)
            rows.append(dict(date=when.normalize(), expiry=when + pd.Timedelta(days=30),
                             timestamp_utc=when, strike=strike, option_type=side, price=premium / index,
                             index_price=index, discount=discount))
    result = parity_basis(pd.DataFrame(rows), minimum_pairs=2, minimum_strikes=2)
    np.testing.assert_allclose(result.parity_basis.iloc[0], forward / index)
    assert result.parity_strikes.iloc[0] == 2
    thin = parity_basis(pd.DataFrame(rows[:2]), minimum_pairs=2, minimum_strikes=2)
    assert np.isnan(thin.parity_basis.iloc[0])
