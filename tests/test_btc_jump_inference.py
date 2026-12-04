import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.btc_jump_inference import (
    _calibrate, _coordinates, _fit_at_zero, _fit_jump, _grid_interval, _jump_starts,
    analyze_panel, fit_quote_noise, jump_share, simulate_quotes,
)
from src.estimate import OptionPanel, _PreparedPanel
from src.pricing import BatesParams, price


@pytest.fixture
def toy():
    rng = np.random.default_rng(411)
    weeks = np.array([0, 1, 3, 5, 6, 8])
    dates = np.datetime64("2025-01-01") + (7 * weeks).astype("timedelta64[D]")
    states = np.array([.30, .35, .29, .41, .32, .33])
    params = BatesParams(.65, 2., .82, -.45)
    rows = []
    for t, date in enumerate(dates):
        maturities = (.07, .23) if t != 1 else (.07,)
        for maturity in maturities:
            strike = np.tile([.82, .91, 1., 1.09, 1.2], 2)
            calls = np.tile([False, False, True, True, True], 2)
            rate = .034 + .001 * t
            prices = price(1., strike, maturity, rate, states[t], params, calls)
            for k, call, premium in zip(strike, calls, prices):
                group = 2 * (maturity > .15) + call
                y = premium + 3e-4 * np.sin(.6 * weeks[t] + group * .2) + rng.normal(0., 2e-4)
                rows.append(dict(date=date, maturity=maturity, strike_over_forward=k, rate=rate,
                                 is_call=call, premium_over_forward=y, group_id=group,
                                 normalized_tick=.0001, moneyness_bin=5))
    frame = pd.DataFrame(rows).sample(frac=1, random_state=9).reset_index(drop=True)
    return frame, OptionPanel(*(frame[c].to_numpy() for c in (
        "date", "maturity", "strike_over_forward", "rate", "is_call", "premium_over_forward",
    )))


def test_free_fit_includes_exact_sv_and_fixed_share_reprofiles_states(toy):
    _, panel = toy
    prepared = _PreparedPanel(panel)
    sv = _fit_at_zero(prepared, None, 150)
    assert sv.success and sv.params.lam == 0
    rare, dense = _jump_starts(sv.params, prepared.scale)
    free = _fit_jump(prepared, None, (rare, dense), sv, 150)
    fixed = _fit_jump(prepared, .25, (rare, dense), None, 150)
    assert free.success and fixed.success
    assert free.loglik >= sv.loglik
    assert jump_share(fixed.params) == pytest.approx(.25, abs=1e-14)
    assert np.max(np.abs(fixed.variance - sv.variance)) > 1e-3
    assert fixed.params.alpha != sv.params.alpha

    lower, _, encode, decode = _coordinates(None)
    x = encode(rare)
    x[4] = lower[4]
    no_jumps = decode(x)
    assert no_jumps.lam == 0
    np.testing.assert_allclose(prepared.surface(no_jumps, sv.variance, derivative=False),
                               prepared.surface(sv.params, sv.variance, derivative=False), atol=1e-12)


@pytest.mark.parametrize("share", [.001, .5, .99, .999])
def test_fixed_share_coordinates_preserve_bounds_and_constraint(share):
    lower, upper, encode, decode = _coordinates(share)
    for x in (lower, upper, (lower + upper) / 2):
        params = decode(x)
        assert 0 < params.lam <= 60 + 1e-10
        assert jump_share(params) == pytest.approx(share)
        np.testing.assert_allclose(decode(encode(params)).alpha, params.alpha, rtol=1e-8, atol=1e-12)


def test_quote_noise_estimates_trade_dispersion_and_keeps_gaps(toy):
    frame, panel = toy
    sign = frame.groupby(["group_id", "date"]).cumcount().to_numpy() % 2 * 2 - 1
    weeks = (panel.day - panel.day.min()).astype(int) // 7
    group_effect = (1 + frame.group_id.to_numpy()) * 1e-3 * np.sin(.3 * weeks)
    noise = fit_quote_noise(panel, frame.group_id, group_effect + 1e-4 * sign)
    assert tuple(np.unique(noise.row_week)) == (0, 1, 3, 5, 6, 8)
    np.testing.assert_allclose(noise.components.trade_variance,
                               noise.cells.groupby("group_id").within_ss.sum()
                               / noise.cells.groupby("group_id").within_df.sum())
    assert np.all(noise.components.shock_variance > 0)
    assert np.all(noise.components.ar1 > 0)
    assert noise.correlations.weeks_in_common.min() == 5
    assert np.min(np.linalg.eigvalsh(noise.innovation_correlation)) > 0
    draw = simulate_quotes(panel, panel.premium_over_forward, noise, np.random.default_rng(42))
    for name in ("day", "maturity", "strike_over_forward", "rate", "is_call"):
        np.testing.assert_array_equal(getattr(draw, name), getattr(panel, name))
    assert np.any(draw.premium_over_forward != panel.premium_over_forward)


def test_rank_p_failure_rule_and_grid_gaps():
    draws = np.r_[np.arange(19.), np.nan]
    assert _calibrate(40, draws, .1)["p_value"] == pytest.approx(2 / 21)
    assert _calibrate(40, draws, .1)["critical_lr"] == 18
    assert _calibrate(40, draws, .05)["rejects"] is False
    assert _calibrate(40, np.arange(19.), .05)["rejects"] is False
    assert _calibrate(40, draws[:2].tolist() + [np.nan, np.nan], .05)["p_value"] is None
    data = [dict(share_fixed=q, rejects=answer)
            for q, answer in zip([0., .1, .2, .3, .4], [False, False, True, None, False])]
    runs = _grid_interval(data)
    assert runs[0] == dict(first_accepted=0., last_accepted=.1, lower_adjacent=None,
                           lower_adjacent_rejects=None, upper_adjacent=.2, upper_adjacent_rejects=True)
    assert runs[1]["lower_adjacent_rejects"] is None
    assert runs[1]["upper_adjacent"] is None


def test_synthetic_profile_and_both_bootstrap_refits(toy, monkeypatch, tmp_path):
    from src import analysis_panel, pricing_checks, run_analysis
    from src import btc_jump_inference as inference

    frame, _ = toy
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    config["reporting"]["calibration"]["repetitions"] = 3
    config_path = tmp_path / "toy_config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    calls = []
    fit_jump = inference._fit_jump

    def trace(prepared, q, starts, nested, budget):
        calls.append(q)
        return fit_jump(prepared, q, starts, nested, budget)

    monkeypatch.setattr(inference, "_fit_jump", trace)
    monkeypatch.setattr(inference, "analyze_panel",
                        lambda frame, config, **kwargs: analyze_panel(frame, config, share_grid=(0., .25), **kwargs))
    monkeypatch.setattr(run_analysis, "verify_archive", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_preregistration", lambda *args: {config_path})
    monkeypatch.setattr(run_analysis, "verify_forward_audit", lambda *args: set())
    monkeypatch.setattr(run_analysis, "verify_simulations", lambda *args: (set(), None))
    monkeypatch.setattr(pricing_checks, "table1_checks", lambda: [{"within_tolerance": True}] * 25)
    monkeypatch.setattr(analysis_panel, "load_analysis_panel", lambda *args: SimpleNamespace(panel=frame))
    out = tmp_path / "btc_jump_inference"
    arguments = ["--config", str(config_path), "--analysis-dir", str(tmp_path), "--out-dir", str(out)]
    bootstrap = inference._bootstrap

    def verify_observed_before_null(panel, share, *args):
        from src.fit_progress import read_checked

        if share == 0:
            observed = read_checked(out / "observed_fit_preliminary.json")
            assert observed["status"] == "preliminary_unbootstrapped"
            assert observed["observed_lr"] >= 0
            assert [row["model"] for row in observed["fits"]] == ["SV", "SVJD"]
            assert all(set(row) == {"model", "success", "sse", "loglik", "sigma_v"} for row in observed["fits"])
            assert not ({"p_value", "q", "observed_free_svjd_share"} & observed.keys())
        return bootstrap(panel, share, *args)

    monkeypatch.setattr(inference, "_bootstrap", verify_observed_before_null)
    assert inference.main([*arguments, "--null-only"]) is None
    null_only = json.loads((out / "jump_inference.json").read_text())
    assert null_only["profile_status"] == "not_requested"
    assert null_only["bootstrap_completed"] == 3
    assert not (out / "share_profile.csv").exists()

    def interrupt_after_null(panel, share, *args):
        if share > 0:
            raise KeyboardInterrupt
        return bootstrap(panel, share, *args)

    monkeypatch.setattr(inference, "_bootstrap", interrupt_after_null)
    with pytest.raises(KeyboardInterrupt):
        inference.main(arguments)
    partial = json.loads((out / "jump_inference.json").read_text())
    assert partial["profile_status"] == "in_progress"
    assert partial["bootstrap_completed"] == 3
    assert partial["p_value"] == null_only["p_value"]
    assert partial["null_checkpoint_reused"] is True
    assert len(pd.read_csv(out / "share_profile.csv")) == 1
    calls.clear()
    monkeypatch.setattr(inference, "_bootstrap", bootstrap)
    assert inference.main(arguments) is None
    summary = json.loads((out / "jump_inference.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["outputs"]["jump_inference.json"] == run_analysis.sha256(out / "jump_inference.json")
    assert manifest["outputs"]["null_draws.csv"] == run_analysis.sha256(out / "null_draws.csv")
    assert summary["bootstrap_completed"] == 3
    assert summary["p_value"] == partial["p_value"]
    assert summary["profile_status"] == "completed"
    assert summary["status"] == "ok"
    assert 0 <= summary["observed_free_svjd_share"] < 1
    assert 1 + 3 <= calls.count(None) < 1 + 2 * 3
    assert calls.count(.25) == 1 + 3
    profile = pd.read_csv(out / "share_profile.csv")
    assert profile["share_fixed"].tolist() == [0., .25]
    assert profile.loc[0, "lr"] == summary["lr"]
    assert profile.loc[0, "p_value"] == summary["p_value"]
    assert profile["bootstrap_completed"].tolist() == [3, 3]
    assert profile["checkpoint_reused"].tolist() == [True, False]
    null_draws = pd.read_csv(out / "null_draws.csv")
    assert (null_draws["lr"] >= 0).all()
    assert null_draws["free_share"].between(0., 1.).all()
    assert len(pd.read_csv(out / "profile_draws.csv")) == 3
    assert len(pd.read_csv(out / "variance_paths.csv")) == 3 * frame.date.nunique()
    calls.clear()
    assert inference.main(arguments) is None
    assert not calls
