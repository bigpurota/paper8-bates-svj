from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, poisson

from src.pricing import log_characteristic
from src.returns_power import MarkDensity, PAPER_SVJDC, _bootstrap_pvalues, _crossing
from src.returns_test import (
    ReturnModel,
    WEEK,
    attach_variance,
    bootstrap_p,
    btc_weekly_transitions,
    chi_bar_p,
    fourier_density,
    return_samples,
    return_summary,
    simulate_returns,
    spot_jump_test,
    table6,
    weekly_transitions,
)


def test_fourier_matches_compensated_merton_at_unequal_intervals():
    variance = .16
    model = ReturnModel(alpha=.32, beta=2, sigma_v=0, rho=0, lam=3.1, kbar=.08,
                        delta=.12, c0=.14, cv=.7)
    r = np.linspace(-.4, .45, 59)
    dt = np.resize([WEEK, 2 * WEEK, 4 * WEEK], len(r))
    counts = np.arange(14)[:, None]
    mark_mean = np.log1p(model.kbar) - model.delta**2 / 2
    mean = (model.c0 + (model.cv - .5) * variance - model.lam * model.kbar) * dt
    expected = np.sum(poisson.pmf(counts, model.lam * dt) * norm.pdf(
        r, mean + counts * mark_mean, np.sqrt(variance * dt + counts * model.delta**2)
    ), axis=0)
    np.testing.assert_allclose(fourier_density(r, dt, variance, model), expected,
                               atol=2e-11, rtol=2e-10)


def test_fourier_integrates_to_one_for_physical_stochastic_variance():
    model = replace(PAPER_SVJDC, c0=.04, cv=1.8)
    grid = np.linspace(-1., 1., 4001)
    density = fourier_density(grid, 4 * WEEK, .025, model, nodes=640)
    assert np.trapezoid(density, grid) == pytest.approx(1., abs=1e-8)
    assert density.min() > -1e-10


def test_power_fft_matches_direct_fourier_at_interior_points():
    model = PAPER_SVJDC
    r = np.array([-.10, -.024, -.005, 0., .017, .103])
    v = np.array([.008, .015, .03, .009, .018, .023])
    grid = MarkDensity(model, .04, points=8192, variance_nodes=169)
    # The FFT grid excludes the compensator, which is an exact location shift.
    log_marks, _ = grid._evaluate(r + model.lam * model.kbar * WEEK, *grid.condition(v))
    expected = fourier_density(r, WEEK, v, model)
    actual = poisson.pmf(grid.counts, model.lam * WEEK) @ np.exp(log_marks)
    np.testing.assert_allclose(actual, expected, rtol=.003, atol=1e-8)


def test_cir_return_simulator_matches_characteristic_function():
    model = replace(PAPER_SVJDC, c0=.06, cv=2.3)
    v0 = np.full(40_000, .013)
    r, v1 = simulate_returns(model, v0, WEEK, np.random.default_rng(20261204), steps=64)
    u = np.array([3., 12., 50., 110.])
    expected = np.exp(log_characteristic(u, WEEK, v0[0], model.pricing_params(),
                                         drift=model.c0, variance_drift=model.cv - .5))
    realized = np.exp(1j * u[:, None] * r).mean(axis=1)
    np.testing.assert_allclose(realized, expected, atol=.008, rtol=0)
    assert np.min(v1) >= 0


def test_bootstrap_p_with_ties_and_no_zero_pvalue():
    simulated = np.array([0., .1, 1., 1.])
    assert bootstrap_p(2., simulated) == 1 / 5
    assert bootstrap_p(1., simulated) == 3 / 5
    assert bootstrap_p(0., simulated) == 1
    assert chi_bar_p(0.) == 1
    assert chi_bar_p(2.70554345) == pytest.approx(.05, abs=1e-7)
    np.testing.assert_equal(_bootstrap_pvalues(simulated, [2., 1., 0.]), [1 / 5, 3 / 5, 1.])


def test_spot_bootstrap_is_reproducible_after_outlier_selection():
    r = np.r_[np.random.default_rng(6).normal(0, .012, 36), .10]
    first = spot_jump_test(r[:-1], rng=np.random.default_rng(9), repetitions=12, before_trimming=r)
    second = spot_jump_test(r[:-1], rng=np.random.default_rng(9), repetitions=12, before_trimming=r)
    assert first == second
    assert first[0]["p_bootstrap"] == bootstrap_p(first[0]["lr"], first[1])
    assert len(first[1]) == 12


def test_no_weekly_bridging_and_variance_uses_start_date():
    days = pd.to_datetime(["2025-01-01", "2025-01-08", "2025-01-22", "2025-01-29"])
    transitions = weekly_transitions(pd.Series([100., 110., 50., 60.], index=days))
    assert list(transitions.date_start) == [days[0], days[2]]
    predictors = pd.DataFrame(dict(date=days, variance=[.01, .02, .03, .04]))
    matched = attach_variance(transitions, predictors)
    np.testing.assert_equal(matched.variance.to_numpy(), [.01, .03])
    np.testing.assert_equal(matched.dt.to_numpy(), [WEEK, WEEK])
    transitions["timestamp_utc_start"] = transitions.date_start.dt.tz_localize("UTC") + pd.Timedelta(hours=14)
    predictors["available_at"] = days.tz_localize("UTC") + pd.to_timedelta([13, 13, 17, 13], unit="h")
    np.testing.assert_equal(attach_variance(transitions, predictors).variance.to_numpy(), [.01])


def test_futures_switch_between_pairs_but_never_within_pair():
    def quote(date, instrument, expiry, price, minutes=1):
        return dict(date=date, instrument_name=instrument, expiry=pd.Timestamp(expiry, tz="UTC"),
                    timestamp_utc=pd.Timestamp(date, tz="UTC") + pd.Timedelta(hours=14, minutes=minutes),
                    price=price, trade_seq=1, currency="BTC", kind="future", settlement="inverse",
                    is_quarterly=True, combo_id=None, combo_trade_id=None, block_trade_id=None)

    trades = pd.DataFrame([
        quote("2025-03-19", "MAR", "2025-03-28", 100.),
        quote("2025-03-19", "MAR", "2025-03-28", 123., minutes=4),
        quote("2025-03-26", "MAR", "2025-03-28", 101.),
        quote("2025-03-26", "JUN", "2025-06-27", 110.),
        quote("2025-04-02", "JUN", "2025-06-27", 112.),
        quote("2025-04-09", "JUN", "2025-06-27", 115., minutes=6),
    ])
    sample = dict(primary_window=["14:00", "17:00"], start_date="2025-03-01", end_date="2025-04-30")
    pairs = btc_weekly_transitions(trades, sample)
    assert list(pairs.instrument_name) == ["MAR", "JUN"]
    np.testing.assert_allclose(pairs.log_return.to_numpy(), np.log([101 / 100, 112 / 110]))


def test_moments_and_power_crossing():
    dates = pd.date_range("2025-01-01", periods=7, freq="W-WED")
    transitions = weekly_transitions(pd.Series(np.exp([0, .01, 0, .05, -.15, -.14, -.13]), index=dates))
    (_, full, _), (_, trimmed, excluded) = return_samples(transitions)
    assert return_summary(full.log_return)["n"] == 6
    assert return_summary(trimmed.log_return)["n"] == 5
    assert excluded.log_return == pytest.approx(-.20)
    curve = pd.DataFrame(dict(years=[2., 6., 8.], power=[.4, .7, .9]))
    assert _crossing(curve)["years_to_80"] == pytest.approx(7.)
    assert _crossing(curve.iloc[:2])["method"] == "not_reached_on_grid"


def test_table6_refits_both_jump_tests_on_the_same_null_draw():
    rng = np.random.default_rng(42)
    variance = rng.uniform(.13, .5, 30)
    dt = np.full_like(variance, WEEK)
    model = ReturnModel(alpha=.7, beta=2.5, sigma_v=.5, rho=-.4,
                        lam=.6, kbar=-.15, delta=.17, c0=.04, cv=.3)
    r, _ = simulate_returns(model, variance, dt, rng, steps=64)
    r[6] = -.36
    fits, tests, bootstrap = table6(r, dt, variance, model, repetitions=2, rng=rng,
                                    nodes=128, fixed_beta=True, name="synthetic")
    assert fits.success.all()
    tests = tests.set_index("hypothesis")
    free = tests.loc["no_jumps_free_marks"]
    target = tests.loc["no_jumps_option_marks"]
    assert np.isnan(free.p_reference)
    assert target.p_reference == chi_bar_p(target.lr)
    assert free.lr >= target.lr > 0
    assert len(bootstrap) == 2
    for hypothesis in ("no_jumps_free_marks", "no_jumps_option_marks"):
        assert tests.loc[hypothesis, "p_bootstrap"] == bootstrap_p(
            tests.loc[hypothesis, "lr"], bootstrap[hypothesis]
        )
