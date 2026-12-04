import pytest

from src.build_history_deck import Evidence, conditional_jump_bound, inference
from src.fit_progress import write_checked
from src.run_manifest import sha256


def test_pending_tests_keep_the_historical_speech_unclassified(tmp_path):
    values = {}
    status = inference(Evidence(), tmp_path, {}, values, {}, {"size_identification_status": "failed"}, None, 1.0)

    assert status == {"svc": "pending", "btc_jump": "pending", "speech_variant": None}
    assert "pending" in values["us.jump.test_sentence"]
    assert "simulation recovery failed" in values["us.jump.size_sentence"]


def test_conditional_bound_counts_failed_and_larger_draws(tmp_path):
    source = {"src/btc_jump_inference.py": "source"}
    initial = {"panel_sha256": "panel", "stock_key": "run", "q0_point_sha256": "point",
               "observed_initial_lr": 10., "stock_source_sha256": source["src/btc_jump_inference.py"]}
    (tmp_path / "null_draws.csv").write_text(
        "replication,share_fixed,lr\n" + "".join(f"{i},0,1.0\n" for i in range(1, 19))
        + "19,0,10.5\n20,0,\n"
    )
    (tmp_path / "observed_null_fit.csv").write_text("share_fixed,loglik\n0,100\n")
    (tmp_path / "null_variance.csv").write_text("date,variance\n2026-01-07,0.3\n")
    checkpoint = {"sha256": sha256(tmp_path / "null_draws.csv")}
    write_checked(tmp_path / "null_snapshot.json", {
        "panel_sha256": "panel", "stock_key": "run", "point_sha256": "point", "source_sha256": source,
        "checkpoint": checkpoint, "status": "draw_checkpoint_only",
        "outputs": {path.name: sha256(path) for path in tmp_path.glob("*.csv")},
    })
    bound = {"status": "conditional_upper_bound", "checkpoint": checkpoint, "initial": initial,
             "threshold_tolerance": 1e-8, "repetitions": 20, "completed": 19, "failures": 1,
             "minimum_completion_met": True, "exceedances_at_initial_lr": 1, "p_upper_bound": 3 / 21}
    path = tmp_path / "null_p_upper_bound.json"
    write_checked(path, bound)

    assert conditional_jump_bound(Evidence(), tmp_path, 20, 100., 1) == (3, 21)
    write_checked(path, bound | {"p_upper_bound": 1 / 21})
    with pytest.raises(ValueError, match="does not reproduce"):
        conditional_jump_bound(Evidence(), tmp_path, 20, 100., 1)
