import json
from dataclasses import asdict

import numpy as np
import pytest

from src import r9_calibration as r9
from src.estimate import OptionPanel, _PreparedPanel, fit
from src.fit_progress import read_checked, write_checked
from src.joint_fit import _summarize_lr, joint_comparison
from src.pricing import BatesParams, price
from src.vol_timeseries import simulate_cir

SEED = 11


@pytest.fixture(scope="module")
def synthetic_panel():
    # The synthetic SVJD panel of tests/test_joint_fit.py.
    rng = np.random.default_rng(42)
    offsets = np.r_[0, 7, 14, 21, 28, 42, 49, 56, 63, 70, 77, 84]
    days = np.datetime64("2025-01-08") + offsets
    t = np.repeat([.07, .28], 9)
    strike = np.tile(np.linspace(.82, 1.18, 9), 2)
    call = strike >= 1
    params = BatesParams(.32, 1.6, .48, -.35, 1.1, -.06, .30)
    physical = (params.alpha, 2.5, params.sigma_v)
    path = simulate_cir(physical, .28, np.diff(offsets) / 365, rng)
    values = price(1, strike, t, .03, path[:, None], params, call)
    observed = values + rng.normal(0, .0018, values.shape)
    shape = values.shape
    return OptionPanel(
        np.repeat(days, len(strike)), np.tile(t, len(days)), np.tile(strike, len(days)),
        np.full(np.prod(shape), .03), np.tile(call, len(days)), observed.ravel(),
    )


@pytest.fixture(scope="module")
def comparison(synthetic_panel):
    """forward_sensitivity's call: option-only SVJD warm start, two registered draws."""
    svjd = fit(synthetic_panel, "SVJD", compute_se=False)
    assert svjd.success
    result = joint_comparison(synthetic_panel, svjd_fit=svjd, bootstrap_repetitions=2, seed=SEED)
    assert np.isfinite(result.r9.statistic) and result.svjdc.success
    return result


def _dt(panel):
    return np.diff(_PreparedPanel(panel).days).astype(int) / 365


def _identity():
    return dict(run_id="synthetic", seed=SEED, repetitions=2, maxiter=550, max_nfev=150, jump_warm_start=True,
                config_sha256="c", panel_sha256="p", cache_sha256={}, source_sha256={}, published_sha256={})


def test_r9_draws_match_joint_comparison(synthetic_panel, comparison):
    dt = _dt(synthetic_panel)
    state = dict(params=asdict(comparison.svc.params), physical=list(comparison.svc.physical_params),
                 variance=comparison.svc.variance.tolist(), option_noise_sd=float(comparison.svc.option_noise_sd),
                 joint_loglik=float(comparison.svc.loglik), success=bool(comparison.svc.success))
    svc = r9._restore_null(json.loads(json.dumps(state)))
    for index, seed in enumerate(np.random.SeedSequence(SEED).spawn(199)[:2]):
        got = r9._draw((synthetic_panel, dt, svc, seed, True, 550, 150))
        assert set(got["seconds"]) >= {"sv_option", "svjd_option", "svc_and_free_sv", "svjdc"}
        for value, expected in ((got["r9"], comparison.r9.bootstrap_lr[index]),
                                (got["r7"], comparison.r7.bootstrap_lr[index])):
            if np.isfinite(expected):
                assert value == pytest.approx(expected, rel=0, abs=1e-9)
            else:
                assert value is None


def test_calibrate_matches_joint_comparison_and_resumes(synthetic_panel, comparison, tmp_path, capsys):
    dt = _dt(synthetic_panel)
    out = tmp_path / "r9"
    summary = r9.calibrate(synthetic_panel, dt, _identity(), out, repetitions=2, workers=3)
    observed = read_checked(out / r9.NULL_FILE)
    jump = read_checked(out / r9.JUMP_FILE)
    # Observed SVC, R7 and R9 equal joint_comparison's point fits.
    assert observed["svc_state"]["joint_loglik"] == comparison.svc.loglik
    assert observed["statistic_r7"] == pytest.approx(comparison.r7.statistic, rel=0, abs=1e-9)
    assert jump["warm_start_used"] and jump["published_svjd_check"] is None
    assert jump["statistic_r9"] == pytest.approx(comparison.r9.statistic, rel=0, abs=1e-9)
    assert jump["svjdc"]["joint_loglik"] == pytest.approx(comparison.svjdc.loglik, rel=0, abs=1e-9)
    # Pool draws equal both columns of the joint_comparison draws.
    for index in range(2):
        record = read_checked(out / "draws" / f"{index:03d}.json")
        assert record["identity_sha256"] == summary["observed_null_sha256"]
        for value, expected in ((record["r9"], comparison.r9.bootstrap_lr[index]),
                                (record["r7"], comparison.r7.bootstrap_lr[index])):
            assert value == pytest.approx(expected, rel=0, abs=1e-9)
    expected = _summarize_lr(comparison.r9.statistic, comparison.r9.bootstrap_lr)
    assert summary["status"] == "ok"
    assert summary["r9"]["p_bootstrap"] == pytest.approx(expected.p_value)
    assert "p_chi2_None_diagnostic" not in summary["r9"]
    assert summary["r7_byproduct"]["p_bootstrap"] == pytest.approx(comparison.r7.p_value)
    manifest = read_checked(out / r9.MANIFEST_FILE)
    assert manifest["output_sha256"]["draws/001.json"] == r9.sha256(out / "draws" / "001.json")
    assert manifest["output_sha256"][r9.SUMMARY_FILE] == r9.sha256(out / r9.SUMMARY_FILE)

    # A rerun finds every unit on disk and repeats no fit.
    stamps = {path.name: path.stat().st_mtime_ns for path in (out / "draws").glob("*.json")}
    capsys.readouterr()
    again = r9.calibrate(synthetic_panel, dt, _identity(), out, repetitions=2, workers=3)
    assert "running 0 draws with" in capsys.readouterr().out
    assert stamps == {path.name: path.stat().st_mtime_ns for path in (out / "draws").glob("*.json")}
    assert again["r9"] == summary["r9"]
    with pytest.raises(ValueError, match="another panel"):
        r9.calibrate(synthetic_panel, dt, _identity() | dict(seed=SEED + 1), out, repetitions=2)


def _fake_null(panel, dt, **_):
    svc = BatesParams(.3, 1.5, .4, -.3)
    fit_ = type("Fit", (), dict(params=svc, physical_params=(.3, 2., .4), variance=np.full(12, .2),
                                option_noise_sd=.001, loglik=10., option_loglik=9., cir_loglik=1., success=True,
                                niter=3, message="ok", at_bounds=(), model="SVC", alpha_physical=.3,
                                beta_physical=2., sigma_v_physical=.4))
    free = type("Free", (fit_,), dict(model="SV_unrestricted", loglik=11.))
    option = type("Option", (), dict(model="SV", loglik=9., success=True, nfev=4, at_bounds=(), params=svc))
    return option, fit_, free, 1.


def _fake_jump(statistic, loglik=20.):
    def run(task):
        return dict(option=dict(model="SVJD", loglik=loglik, success=True, nfev=1, at_bounds=[], params={}),
                    svjdc=dict(model="SVJDC", joint_loglik=15.), statistic_r9=statistic, warm_start_used=True,
                    seconds=dict(total=1.), cpu_seconds=1.)
    return run


def _fake_draw(values):
    def run(task):
        seed = task[3]
        value = values[seed.spawn_key[0]]
        return dict(r9=value, r7=1., seconds=dict(total=1.), cpu_seconds=2.,
                    fits=dict(svc=dict(success=True), svjdc=dict(success=value is not None, lam=0. if value == 0 else 1.)))
    return run


def test_accounting_shards_and_published_check(monkeypatch, tmp_path):
    values = [0., 3., None, 6., 1., 2., 0., 7., 4., 9.]
    monkeypatch.setattr(r9, "observed_null", _fake_null)
    monkeypatch.setattr(r9, "observed_jump", _fake_jump(5.))
    monkeypatch.setattr(r9, "_draw", _fake_draw(values))
    identity = _identity() | dict(repetitions=10)
    out = tmp_path / "accounting"
    with pytest.raises(ValueError, match="written by shard 0"):
        r9.calibrate(None, None, identity, out, repetitions=10, shard=(1, 3))
    r9.calibrate(None, None, identity, out, published_svjd=20.02, repetitions=10, shard=(0, 3), limit=0)
    assert read_checked(out / r9.JUMP_FILE)["published_svjd_check"] is True
    (out / r9.JUMP_FILE).unlink()
    partial = r9.calibrate(None, None, identity, out, published_svjd=20.02, repetitions=10, shard=(1, 3))
    assert partial["status"] == "incomplete"
    assert sorted(path.name for path in (out / "draws").glob("*.json")) == ["001.json", "004.json", "007.json"]
    assert not (out / r9.JUMP_FILE).exists()  # observed SVJDC runs on shard 0 only
    r9.calibrate(None, None, identity, out, published_svjd=20.02, repetitions=10, shard=(0, 3), limit=2)
    assert sorted(path.name for path in (out / "draws").glob("*.json"))[:3] == ["000.json", "001.json", "003.json"]
    assert read_checked(out / r9.JUMP_FILE)["published_svjd_check"] is True
    summary = r9.calibrate(None, None, identity, out, published_svjd=20.02, repetitions=10)
    # Failed draw counts as an exceedance: (1 + #{6, 7, 9} + 1 failure) / 11.
    assert summary["status"] == "ok"
    assert summary["r9"]["p_bootstrap"] == pytest.approx(5 / 11)
    assert summary["r9"]["exceedances"] == 3 and summary["r9"]["failed_draws"] == 1
    assert summary["draw_diagnostics"]["r9_zero"] == 2
    assert summary["draw_diagnostics"]["svjdc_zero_intensity"] == 2
    assert summary["r7_byproduct"]["statistic"] == pytest.approx(2.)

    # A forged draw record is rejected; a mismatching published SVJD fit withholds the p-value status.
    record = read_checked(out / "draws" / "000.json")
    write_checked(out / "draws" / "000.json", record | dict(identity_sha256="x"))
    with pytest.raises(ValueError, match="another observed fit"):
        r9.summarize(out, 10)
    write_checked(out / "draws" / "000.json", record)
    (out / r9.JUMP_FILE).unlink()
    monkeypatch.setattr(r9, "observed_jump", _fake_jump(5., loglik=20.2))
    flagged = r9.calibrate(None, None, identity, out, published_svjd=20.02, repetitions=10)
    assert flagged["status"] == "observed_svjd_differs_from_published"
    assert flagged["r9"]["p_bootstrap"] == pytest.approx(5 / 11)


def test_r7_crosscheck_reads_r7_module_draws(monkeypatch, tmp_path):
    monkeypatch.setattr(r9, "observed_null", _fake_null)
    monkeypatch.setattr(r9, "observed_jump", _fake_jump(5.))
    monkeypatch.setattr(r9, "_draw", _fake_draw([1., 2.]))
    out = tmp_path / "run" / "r9_calibration"
    observed_r7 = tmp_path / "run" / "r7_calibration"
    (observed_r7 / "draws").mkdir(parents=True)
    r9.calibrate(None, None, _identity(), out, repetitions=2)
    state = read_checked(out / r9.NULL_FILE)["svc_state"]
    write_checked(observed_r7 / "observed.json", dict(svc_state={k: state[k] for k in ("params", "physical",
                                                                                         "variance", "option_noise_sd")},
                                                      statistic_r7=2.))
    digest = r9.sha256(observed_r7 / "observed.json")
    write_checked(observed_r7 / "draws" / "000.json", dict(lr=1., identity_sha256=digest, draw=0))
    write_checked(observed_r7 / "draws" / "001.json", dict(lr=1.5, identity_sha256=digest, draw=1))
    check = r9.summarize(out, 2)["r7_module_crosscheck"]
    assert check["same_observed_svc"] and check["observed_r7_difference"] == 0
    assert check["compared_draws"] == 2 and check["mismatched_draws"] == [1]
