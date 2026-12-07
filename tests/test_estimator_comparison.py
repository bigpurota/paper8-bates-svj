import json

import numpy as np
import pandas as pd
import pytest

from src.estimate_alternatives import ols_fit
from src.estimator_comparison import run_panel
from src.fit_progress import read_checked

from tests.test_estimate_alternatives import SVJD_TRUE, synthetic


def test_run_panel_checkpoints_resumes_and_summarizes(tmp_path):
    panel, group, _ = synthetic(SVJD_TRUE, n_days=8, trades=2, seed=5)
    sv = ols_fit(panel, "SV")
    published = {"SV": (sv.params, sv.loglik, sv.se), "SVJD": (SVJD_TRUE, 0., {})}  # wrong SVJD lnL forces a refit
    out = tmp_path / "u3"
    messages = []
    kwargs = dict(identity=dict(run_id="synthetic"), published=published, workers=2,
                  options=dict(iv_starts="warm"), log=messages.append)
    table, lr = run_panel(panel, group, out, **kwargs)
    assert set(zip(table["estimator"], table["model"])) == {(e, m) for e in ("ols", "iv_weighted", "gls")
                                                         for m in ("SV", "SVJD")}
    assert table["status"].eq("ok").all()
    rows = table.set_index(["estimator", "model"])
    assert rows.loc[("ols", "SV"), "ols_source"] == "published_table2"
    assert rows.loc[("ols", "SV"), "lnL"] == pytest.approx(sv.loglik, abs=1e-8)
    assert rows.loc[("ols", "SVJD"), "ols_source"] == "cpu_refit_from_published"
    for column in ("sigma_v_ratio_options_over_series", "half_life_options_months", "half_life_series_months", "cir_sigma_v"):
        assert np.isfinite(rows.xs("SV", level="model")[column].astype(float)).all(), column
    svjd = rows.xs("SVJD", level="model")
    assert np.isfinite(svjd[["lam", "delta", "kbar", "jump_share"]].astype(float)).all().all()
    assert set(lr["estimator"]) == {"ols", "iv_weighted", "gls"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["complete"]
    assert len(manifest["outputs"]) == 11
    assert len(pd.read_csv(out / "variance_paths.csv")) == 6 * 8
    record = read_checked(out / "fits" / "gls_SV.json")
    assert record["extra"]["noise"]["n_groups"] == len(np.unique(group))

    messages.clear()
    again, _ = run_panel(panel, group, out, **kwargs)
    assert sum("checkpoint found" in message for message in messages) == 6
    pd.testing.assert_frame_equal(again.drop(columns="seconds"), table.drop(columns="seconds"))

    # A changed option invalidates the checkpoints of every fit.
    messages.clear()
    run_panel(panel, group, out, **kwargs | dict(estimators=("ols",), models=("SV",),
                                                    options=dict(iv_starts="warm", max_nfev=149)))
    assert not any("checkpoint found" in message for message in messages)
