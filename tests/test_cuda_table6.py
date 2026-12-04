import numpy as np

from src import returns_test as wp3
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
