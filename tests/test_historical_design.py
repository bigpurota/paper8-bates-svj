"""Exercise the calendar and provenance checks without market data or fitting."""

import json

import pandas as pd
import pytest
import yaml

from src.historical_design import (
    COMPARISON_CONFIG, HISTORICAL_CONFIG, historical_snapshot, require_separate_result, scheduled_wednesdays,
)
from src.run_analysis import ROOT, sha256, verify_preregistration, verify_simulations


def copy_comparison(root):
    target = root / COMPARISON_CONFIG.parent
    target.mkdir(parents=True)
    for path in (ROOT / COMPARISON_CONFIG.parent).glob("config*"):
        if path.name.startswith("config_historical"):
            continue
        (target / path.name).write_bytes(path.read_bytes())
    (root / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())


def test_historical_freeze_preserves_the_comparison_and_has_calendar_half(tmp_path):
    copy_comparison(tmp_path)
    base = yaml.safe_load((tmp_path / COMPARISON_CONFIG).read_text())
    design = historical_snapshot(base, "2019-04-03", base["sample"]["end_date"], "fixture source review")
    calendar = scheduled_wednesdays(design["sample"])
    cutoff = design["sample"]["moneyness"]["sigma_atm_calibration"]["final_wednesday_inclusive"]
    assert len(calendar) > 104
    assert cutoff == calendar[len(calendar) // 2 - 1].isoformat()
    assert base["sample"]["start_date"] == "2024-12-04"
    assert verify_preregistration(tmp_path / "config.yaml", tmp_path)
    snapshot = tmp_path / HISTORICAL_CONFIG
    checksum = snapshot.with_suffix(".sha256")
    snapshot.write_text(yaml.safe_dump(design))
    checksum.write_text(sha256(snapshot))
    assert {snapshot, checksum} <= verify_preregistration(snapshot, tmp_path)
    design["sample"]["filters"]["min_premium_ticks_exclusive"] = 0
    snapshot.write_text(yaml.safe_dump(design))
    checksum.write_text(sha256(snapshot))
    with pytest.raises(ValueError, match="beyond its calendar"):
        verify_preregistration(snapshot, tmp_path)
    assert verify_preregistration(tmp_path / "config.yaml", tmp_path)


def test_historical_validation_keeps_the_known_simulation_design(tmp_path):
    copy_comparison(tmp_path)
    base = yaml.safe_load((tmp_path / COMPARISON_CONFIG).read_text())
    design = historical_snapshot(base, "2019-04-03", base["sample"]["end_date"], "fixture source review")
    snapshot = tmp_path / HISTORICAL_CONFIG
    snapshot.write_text(yaml.safe_dump(design))
    src = tmp_path / "src"
    src.mkdir()
    sources = ("estimate.py", "pricing.py", "simulate.py", "vol_timeseries.py")
    for name in sources:
        (src / name).write_text(f"# fixture code {name}\n")
    output = tmp_path / "simulations"
    output.mkdir()
    path = output / "run_manifest.json"
    record = {"config_sha256": sha256(tmp_path / "docs/preregistration/config.yaml"), "panel_checks_passed": True,
              "code_sha256": {f"src/{name}": sha256(src / name) for name in sources}}
    path.write_text(json.dumps(record))
    worlds = ["J", "SV", "BS"]
    pd.DataFrame({"world": worlds, "repetitions": [20] * 3}).to_csv(output / "panel_summary.csv", index=False)
    pd.DataFrame({"world": worlds, "passed": [True] * 3, "check": ["test"] * 3}).to_csv(output / "panel_checks.csv", index=False)
    assert len(verify_simulations(output, design, snapshot, tmp_path)[0]) == 3
    record["config_sha256"] = sha256(snapshot)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="simulation design"):
        verify_simulations(output, design, snapshot, tmp_path)
    with pytest.raises(ValueError, match="separate RUN_ID"):
        require_separate_result(path, design)
