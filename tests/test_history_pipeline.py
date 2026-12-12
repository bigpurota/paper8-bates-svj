"""Verify historical queue and shutdown behavior without market inputs."""

import json
import tarfile
from collections import Counter
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import history_pipeline as launcher
from src.cuda_cli import _dispatch_log, _run_marker


@pytest.mark.parametrize(("coverage_status", "cuda"), [("preliminary", False), ("historical_documented_gaps", False),
                                                       ("historical_documented_gaps", True)])
def test_queue_respects_coverage_and_uses_history_cache_cli(tmp_path, monkeypatch, coverage_status, cuda):
    out = tmp_path / "results"
    cache = tmp_path / "historic-cache"
    cache.mkdir()
    (cache / launcher.AVAILABILITY_FILE).write_text(json.dumps({"status": coverage_status, "counts": {}}))
    invoked = []

    def stage(name, module, *arguments, environment=None):
        invoked.append((name, module, arguments))
        if name == "forward-audit":
            path = Path(arguments[-1])
            path.mkdir(parents=True)
            (path / "manifest.json").write_text(json.dumps({"decision": "supported"}))

    monkeypatch.setattr(launcher, "export_aggregates", lambda *args: None)
    pipeline = SimpleNamespace(out=out, record={}, stage=stage)
    validation = tmp_path / "benchmark.json"
    validation.write_text(json.dumps({"speedup": {"SV": 2.0, "SVJD": 2.1}}))
    args = SimpleNamespace(cache=cache, data_dir=tmp_path, probe_report=tmp_path / "probe.json",
                           unavailable_evidence=tmp_path / "source-evidence.json", reuse_cache=False,
                           normalize_official=False, early_exact_probe=None, uwa=None, uwa_reader=None, summary_dir=None, cuda_jobs=3,
                           cuda_validation=validation if cuda else None, cuda_memory_mib=4096, cuda_device=0,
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
    if cuda:
        assert all(row[1] == "cuda_cli" for row in invoked[2:])
        assert "btc-jump-inference" in invoked[2][2]
        assert invoked[2][2][-2:] == ("--jobs", 3)
        assert pipeline.record["cuda"]["benchmark_speedup"]["SVJD"] == 2.1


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


def test_stage_records_failed_status_if_child_cannot_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(launcher.sys, "executable", str(tmp_path / "missing-python"))
    pipeline = launcher.Pipeline(tmp_path, launcher.now() + timedelta(minutes=2), reserve_minutes=1)

    with pytest.raises(FileNotFoundError):
        pipeline.stage("dummy", "dummy")

    record, = json.loads((tmp_path / "history_pipeline.json").read_text())["stages"]
    assert record["status"] == "failed"
    assert "missing-python" in record["error"]
    assert "ended_at_utc" in record


def test_cuda_marker_accepts_audit_and_launcher_and_reports_dispatch(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "forward_audit").mkdir()
    (tmp_path / "history_pipeline.json").touch()
    _run_marker(tmp_path, {"precision": "float64"})
    directory = tmp_path / "dispatch"
    directory.mkdir()
    dispatch = Counter()
    finish = _dispatch_log(dispatch, directory)
    path, = directory.glob("*.json")
    assert json.loads(path.read_text())["process_finished"] is False
    dispatch.update(project_cuda=4, adjoint_cpu=2)
    finish()
    result = json.loads(path.read_text())
    assert result["process_finished"] is True
    assert result["dispatch"] == {"project_cuda": 4, "project_cpu": 0, "adjoint_cuda": 0, "adjoint_cpu": 2}


def test_aggregate_export_excludes_market_rows_and_checks_result_hashes(tmp_path):
    out = tmp_path / "sample"
    out.mkdir()
    table = out / "table2.csv"
    table.write_text("model,SSE\nSV,0.2\n")
    raw = out / "variance_paths.csv"
    raw.write_text("variance per week\n")
    outputs = {path.name: launcher.digest(path) for path in (raw, table)}
    (out / "analysis_manifest.json").write_text(json.dumps({"outputs": outputs}))
    result = tmp_path / "sample.tar.gz"
    launcher.export_aggregates(out, result)
    with tarfile.open(result) as bundle:
        assert bundle.getnames() == ["sample/analysis_manifest.json", "sample/table2.csv"]
    table.write_text("corrupted\n")
    with pytest.raises(ValueError, match="outputs changed"):
        launcher.export_aggregates(out, result)
