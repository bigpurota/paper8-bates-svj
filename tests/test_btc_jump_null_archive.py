import shutil

import pytest

from src import btc_jump_null_archive as archive
from src.run_manifest import ROOT

RUN = ROOT / "results/cuda-btc-historical-20261204"
ARCHIVED = RUN / "btc_jump_null_archive"

pytestmark = pytest.mark.skipif(not (ARCHIVED / "archived_null_bound.json").is_file(),
                                reason="archived BTC null part is not present")


def _part(tmp_path):
    part, interim = tmp_path / "part", tmp_path / "interim"
    part.mkdir()
    interim.mkdir()
    shutil.copyfile(ARCHIVED / "null_draws.csv", part / "0.csv")
    shutil.copyfile(ARCHIVED / "worker_part.json", part / "0.json")
    for name in ("initial_observed_lr.json", "observed_grid_identity.json"):
        shutil.copyfile(ARCHIVED / name, interim / name)
    return part, interim


def test_archived_bound_reproduces(tmp_path):
    part, interim = _part(tmp_path)
    _, _, bound = archive.verify(part, interim, RUN)
    assert bound["completed"] == bound["repetitions"] == 200
    assert bound["p_upper_bound_fraction"] == "2/201"
    assert bound["p_upper_bound"] < bound["alpha"]


def test_changed_draw_is_rejected(tmp_path):
    part, interim = _part(tmp_path)
    lines = (part / "0.csv").read_text().splitlines()
    fields = lines[1].split(",")
    fields[0] = "9999.0"
    lines[1] = ",".join(fields)
    (part / "0.csv").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="worker receipt"):
        archive.verify(part, interim, RUN)


def test_other_point_is_rejected(tmp_path):
    part, interim = _part(tmp_path)
    shutil.copyfile(RUN / "btc_jump_inference/observed_fit_preliminary.json", part / "0.json")
    with pytest.raises((ValueError, KeyError)):
        archive.verify(part, interim, RUN)
