import json

import numpy as np
import pandas as pd
import pytest

from src import returns_test as wp3
from src import cuda_table6 as runner
from src.cuda_table6 import _compare, _draws, _fit_record, _unpack
from src.returns_power import PAPER_SVJDC


def test_registered_draw_shape_and_seed_match_stock_simulation():
    t = np.full(15, wp3.WEEK)
    v = np.linspace(.035, .08, len(t))
    design = {"seed": 20261204, "repetitions": 500}
    rng = np.random.default_rng(np.random.SeedSequence(20261204).spawn(3)[2])
    expected, _ = wp3.simulate_returns(PAPER_SVJDC, np.broadcast_to(v, (500, len(v))), t, rng, steps=64)
    np.testing.assert_array_equal(expected, _draws(t, v, PAPER_SVJDC, design))


def test_round_trip_and_gating_nested_fits():
    fit = wp3.Fit(PAPER_SVJDC, 3.2, True)
    constraints = {name: fit for name in ("delta_equals_options", "unbiased", "no_information")}
    original = fit, fit, fit, constraints
    result = _fit_record(original)
    assert _unpack(result) == original
    result.update(success=True, dispatch={"cuda_calls": 1})
    assert _compare(result, result, observed=False)["passed"]
    failed = {"success": False, "error": "nested fit failed"}
    assert _compare(result, failed, observed=False)["cuda_error"] == "nested fit failed"
    excessive = {**result, "lr": {**result["lr"], "no_jumps_free_marks": 0.1}}
    assert not _compare(result, excessive, observed=False)["passed"]


def test_complete_checkpoint_replays_stock_draw_order_and_reports_no_new_fits(tmp_path, monkeypatch):
    validation, output = tmp_path / "validation", tmp_path / "run"
    validation.mkdir()
    output.mkdir()
    checkpoint = output / ".checkpoints"
    checkpoint.mkdir()
    d = {"seed": 1, "repetitions": 3, "nodes": 192, "fixed_beta": False, "predictor_timing": "verified"}
    model = PAPER_SVJDC
    fit = wp3.Fit(model, 0., True)
    nested = {name: fit for name in runner.FIT_NAMES[3:]}
    stored = _fit_record((fit, fit, fit, nested))
    runner._write(validation / "observed_cpu.json", stored)
    token = runner._digest(runner._json_bytes(stored))
    proof = dict(passed=True, precision="float64", device={}, design=d, loglik_atol=runner.LOG_LIKELIHOOD_ATOL,
                 lr_atol=runner.LR_ATOL, cases=[{"passed": True}] * 3, observed_cpu_sha256=token)
    gate = validation / "table6_fp64_validation.json"
    runner._write(gate, proof)
    v, t = np.full(15, .12), np.full(15, wp3.WEEK)
    for i, draw in enumerate(runner._draws(t, v, model, d), start=1):
        mark = dict(validation_sha256=runner._digest(gate.read_bytes()), observed_cpu_sha256=token,
                    index=i, draw_sha256=runner._digest(draw.tobytes()))
        runner._write(checkpoint / f"draw_{i:03d}.json", dict(marker=mark, result=stored, result_sha256=token))
    monkeypatch.setattr(runner, "device_metadata", lambda _: {})
    monkeypatch.setattr(wp3, "fourier_density", lambda r, *_args, **_kwargs: np.ones_like(r))
    assert runner.production((np.zeros_like(t), t, v), model, d, output, 0, validation, 2) == 0
    result = pd.read_csv(output / "table6_bootstrap.csv")
    assert result.replicate.tolist() == [1, 2, 3]
    assert (result.no_jumps_free_marks == 0).all()
    recorded = checkpoint / "draw_002.json"
    invalid = json.loads(recorded.read_bytes())
    invalid["marker"]["draw_sha256"] = "wrong"
    runner._write(recorded, invalid)
    with pytest.raises(ValueError, match="Invalid Table 6 checkpoint"):
        runner.production((np.zeros_like(t), t, v), model, d, output, 0, validation, 2)
