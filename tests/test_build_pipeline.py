"""Check failure and invalidation cases in the reproduction and report build."""

import hashlib
import sys

import pytest

from src import build_docs, run_manifest


@pytest.fixture
def project(tmp_path, monkeypatch):
    frozen = tmp_path / "docs/preregistration"
    frozen.mkdir(parents=True)
    config = b"seed: 42\n"
    (tmp_path / "config.yaml").write_bytes(config)
    (frozen / "config.yaml").write_bytes(config)
    (frozen / "config.sha256").write_text(hashlib.sha256(config).hexdigest() + "  config.yaml\n")
    monkeypatch.setattr(run_manifest, "ROOT", tmp_path)
    return tmp_path


def run_command(stage, code="pass"):
    return run_manifest.record_stage("fixture", stage, [sys.executable, "-c", code])


def write_result(name, content):
    return ("from pathlib import Path\n"
            f"path = Path('results/fixture') / {name!r}\n"
            "path.parent.mkdir(parents=True, exist_ok=True)\n"
            f"path.write_text({content!r})")


def test_verifier_preserves_nested_stage_manifest(project):
    run_command("sims", write_result("simulations/run_manifest.json", "{\"simulated\": true}"))
    record = run_manifest.verify("fixture", ["sims"])
    assert "results/fixture/simulations/run_manifest.json" in record["output_sha256"]


def test_upstream_rerun_refuses_to_bless_tampered_output(project):
    run_command("data")
    run_command("audit", write_result("iv.csv", "original"))
    (project / "results/fixture/iv.csv").write_text("changed")
    with pytest.raises(ValueError, match="Outputs for audit changed"):
        run_command("data")
    with pytest.raises(ValueError, match="Outputs for audit changed"):
        run_manifest.verify("fixture")


@pytest.mark.parametrize("status", [0, 3])
def test_upstream_rerun_invalidates_transitive_dependents(project, status):
    for stage in ("data", "audit", "tests", "pricing", "sims", "timeseries", "run", "upgrades", "docs", "slides"):
        assert run_command(stage, write_result(f"{stage}.csv", stage)) == 0
    assert run_command("tests", f"raise SystemExit({status})") == status
    manifest = run_manifest.verify("fixture")
    assert manifest["stages"]["timeseries"]["status"] == "success"
    for stage in ("run", "upgrades", "docs", "slides"):
        assert manifest["stages"][stage]["status"] == "invalidated"
        assert f"results/fixture/{stage}.csv" not in manifest["output_sha256"]
    with pytest.raises(ValueError, match=r"slides \(invalidated\)"):
        run_manifest.verify("fixture", ["slides"])


def test_stage_cannot_overwrite_another_stages_output(project):
    run_command("data", write_result("report.csv", "data stage owns it"))
    with pytest.raises(ValueError, match="Outputs for data changed"):
        run_command("audit", write_result("report.csv", "overwritten"))
    with pytest.raises(ValueError, match="Outputs for data changed"):
        run_manifest.verify("fixture")


@pytest.mark.parametrize(("ratio", "p_value", "expected"), [
    ("1.50001", "0.00999", "A"), ("1.5", "0.00999", "B"), ("1.50001", "0.01", "B"),
])
def test_speech_selection_uses_strict_unrounded_values(ratio, p_value, expected):
    config = {"speech": {"variant_a": {"ratio_key": "us.t5.sv.ratio", "p_key": "us.lr.svc.p",
              "ratio_min_exclusive": 1.5, "p_max_exclusive": 0.01}}}
    values = {"us.sv.ratio": "1.50", "us.lr.svc.p": "0.010"}
    raw = {"us.sv.ratio": ratio, "us.lr.svc.p": p_value}
    assert build_docs.speech_variant(values, raw, config) == expected


def test_unselected_branch_can_have_unavailable_values():
    template = """## Слайд 1 · Example (0:15)
**Говорить:** Here is {{us.common}}.
**Вариант A** (rule) — **Говорить:** First {{us.a}}.
**Вариант B** (else) — **Говорить:** Second {{us.b}}.
## Правило выбора ответа
- **Вариант A:** «Answer A.»
- **Вариант B:** «Answer B.»
## Распределение по докладчикам
"""
    result = build_docs.render_speech(template, {"us.common": "a result", "us.b": "branch B"}, "B", "fixture")
    assert "Second branch B." in result
    assert "First" not in result
    assert "{{" not in result
    with pytest.raises(ValueError, match="Missing generated values: us.b"):
        build_docs.render_speech(template, {"us.common": "a result"}, "B", "fixture")
