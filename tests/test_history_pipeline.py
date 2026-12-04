"""Verify historical queue and shutdown behavior without market inputs."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import history_pipeline as launcher


@pytest.mark.parametrize("coverage_status", ["preliminary", "historical_documented_gaps"])
def test_queue_respects_coverage_and_uses_history_cache_cli(tmp_path, coverage_status):
    out = tmp_path / "results"
    cache = tmp_path / "historic-cache"
    cache.mkdir()
    (cache / launcher.AVAILABILITY_FILE).write_text(json.dumps({"status": coverage_status, "counts": {}}))
    invoked = []

    def stage(name, module, *arguments):
        invoked.append((name, module, arguments))
        if name == "forward-audit":
            path = Path(arguments[-1])
            path.mkdir(parents=True)
            (path / "manifest.json").write_text(json.dumps({"decision": "supported"}))

    pipeline = SimpleNamespace(out=out, record={}, stage=stage)
    args = SimpleNamespace(cache=cache, data_dir=tmp_path, probe_report=tmp_path / "probe.json",
                           unavailable_evidence=tmp_path / "source-evidence.json", reuse_cache=False,
                           simulations=tmp_path / "simulations", jobs=4, stages=("jump", "analysis", "sensitivity"))
    if coverage_status == "preliminary":
        with pytest.raises(ValueError, match="coverage is unresolved"):
            launcher.run_queue(pipeline, args)
        assert pipeline.record["status"] == "coverage_unresolved"
        assert [row[0] for row in invoked] == ["cache", "preliminary-audit"]
        assert "--allow-partial" in invoked[1][2]
    else:
        launcher.run_queue(pipeline, args)
        assert [row[0] for row in invoked] == ["cache", "forward-audit", "jump", "analysis", "sensitivity"]
        assert pipeline.record["convention_decision"] == "supported"
    assert invoked[0][1] == "history_cache"
    assert invoked[0][2][-4:] == ("--output", cache, "--unavailable-evidence", args.unavailable_evidence)


def test_stage_stops_child_when_work_budget_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    (tmp_path / "logs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "src/__init__.py").touch()
    (tmp_path / "src/dummy.py").write_text("import time\nprint('started', flush=True)\ntime.sleep(30)\n")
    pipeline = launcher.Pipeline(tmp_path, launcher.now() + timedelta(seconds=62), reserve_minutes=1)
    with pytest.raises(TimeoutError, match="shutdown reserve"):
        pipeline.stage("dummy", "dummy")
    record = json.loads((tmp_path / "history_pipeline.json").read_text())["stages"][0]
    assert record["status"] == "deadline"
    assert record["returncode"] < 0
    assert Path(record["log"]).read_text() == "started\n"
