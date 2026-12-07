import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src import forward_sensitivity as fs
from src import r7_calibration as r7
from src import r7_forward_cases as cases
from src.btc_jump_inference import _panel_digest
from src.estimate import OptionPanel, fit
from src.fit_progress import read_checked
from src.pricing import BatesParams, price
from src.run_analysis import option_panel
from src.vol_timeseries import simulate_cir

R7_IDENTITY_KEYS = {"run_id", "config_sha256", "panel_sha256", "cache_sha256", "source_sha256", "seed",
                    "repetitions", "maxiter", "max_nfev"}


def _frame(n_days=12, seed=42):
    """A synthetic Bates panel with the columns of `analysis_panel` that R7 reads."""
    rng = np.random.default_rng(seed)
    offsets = np.r_[0, 7, 14, 21, 28, 42, 49, 56, 63, 70, 77, 84, 91, 98][:n_days]
    days = np.datetime64("2025-01-08") + offsets
    t = np.repeat([.07, .28], 9)
    strike = np.tile(np.linspace(.82, 1.18, 9), 2)
    call = strike >= 1
    params = BatesParams(.32, 1.6, .48, -.35, 1.1, -.06, .30)
    path = simulate_cir((params.alpha, 2.5, params.sigma_v), .28, np.diff(offsets) / 365, rng)
    values = price(1, strike, t, .03, path[:, None], params, call) + rng.normal(0, .0018, (len(days), len(strike)))
    rows = len(days) * len(strike)
    frame = pd.DataFrame(dict(
        currency="BTC", trade_id=[f"T{index:05d}" for index in range(rows)],
        date=pd.to_datetime(np.repeat(days, len(strike))).tz_localize("UTC"),
        maturity=np.tile(t, len(days)), strike_over_forward=np.tile(strike, len(days)), rate=.03,
        is_call=np.tile(call, len(days)), premium_over_forward=values.ravel(), normalized_tick=1e-4,
        moneyness_bin=np.tile(np.arange(9), 2 * len(days)), group_id=np.arange(rows) // 3,
    ))
    frame["timestamp_utc"] = frame["date"] + pd.Timedelta(hours=8)
    frame["expiry"] = frame["date"] + pd.to_timedelta(np.round(frame["maturity"] * 365), unit="D")
    return frame


def _result(frame, eligible):
    audit = pd.DataFrame([dict(stage="missing_forward", n_before=eligible, n_after=len(frame))])
    return SimpleNamespace(panel=frame.reset_index(drop=True), audit=audit)


def _panels(frame):
    """Four forward panels over one eligible population with different coverage."""
    n = len(frame)
    keep = {
        fs.PRIMARY: np.ones(n, bool),
        fs.NEAREST: np.arange(n) % 17 != 3,
        fs.PARITY: np.arange(n) % 2 == 0,
        fs.IV: np.arange(n) % 5 != 1,
    }
    return {method: _result(frame.loc[mask], n) for method, mask in keep.items()}


def _setup(tmp_path, monkeypatch, frame, *, panels=None, table2=None, sv_loglik=0.):
    tmp_path.mkdir(exist_ok=True)
    config = dict(seed=11, sample=dict(year_basis_days=365))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    analysis = tmp_path / "control-run"
    analysis.mkdir()
    for name in ("analysis_manifest.json", "table2.csv"):
        (analysis / name).write_text("{}\n")
    panel = option_panel(frame, OptionPanel)
    if table2 is None:
        table2 = pd.DataFrame([dict(model="SV", n_trades=len(frame), n_wednesdays=frame.date.nunique(),
                                    lnL=sv_loglik)]).set_index("model")
    checked = {"data/cache/deribit_trades.parquet": "a" * 64}
    monkeypatch.setattr(r7, "_load", lambda *args: (config, panel, frame, table2, checked))
    calls = []

    def build(*args):
        calls.append(args)
        return panels if panels is not None else _panels(frame)

    monkeypatch.setattr(fs, "build_panels", build)
    monkeypatch.setattr(cases, "_verify_forward", lambda *args: set())
    return config_path, analysis, panel, calls


def test_case_selection_follows_registered_order_and_aliases():
    assert cases.select_cases(["all"], ["all"]) == list(fs.CASES)
    assert cases.select_cases([fs.PRIMARY], ["method_specific"]) == [cases.PRIMARY_CASE]
    assert cases.select_cases(["iv", "parity"], ["common", "method_specific"]) == [
        (fs.PARITY, "method_specific"), (fs.PARITY, "common"), (fs.IV, "method_specific"), (fs.IV, "common")]
    with pytest.raises(ValueError):
        cases.select_cases(["futures"], ["common"])


def test_command_line_selects_cases_for_one_pool(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cases, "run", lambda *args, **kwargs: calls.append((args, kwargs)) or [])
    common = ["--config", "c.yaml", "--cache", "cache", "--analysis-dir", "run", "--out-dir", str(tmp_path)]
    assert cases.main([*common, "--forward-method", "all", "--support", "all", "--workers", "128"]) == 0
    assert calls[-1][0][4] == list(fs.CASES) and calls[-1][1]["workers"] == 128
    assert cases.main([*common, "--case", f"{fs.IV}:common", "--case", f"{fs.NEAREST}:method_specific"]) == 0
    assert calls[-1][0][4] == [(fs.NEAREST, "method_specific"), (fs.IV, "common")]
    assert cases.main(common) == 0
    assert calls[-1][0][4] == [cases.PRIMARY_CASE] and calls[-1][1]["primary_dir"] is None
    with pytest.raises(SystemExit):
        cases.main(["--out-dir", str(tmp_path)])


def test_cases_use_forward_points_panels_and_keep_the_primary_identity(tmp_path, monkeypatch):
    frame = _frame()
    config_path, analysis, panel, calls = _setup(tmp_path, monkeypatch, frame)
    primary_dir = tmp_path / "existing_r7_calibration"
    _, selected, inputs, _ = cases.load_cases(config_path, tmp_path / "cache", analysis, tmp_path / "out",
                                              list(fs.CASES), primary_dir=primary_dir)
    assert len(calls) == 1
    by_case = {(case.method, case.support): case for case in selected}
    assert list(by_case) == list(fs.CASES)

    primary = by_case[cases.PRIMARY_CASE]
    # The identity of r7_calibration.run, with no added key, so its checkpoints stay valid.
    assert set(primary.identity) == R7_IDENTITY_KEYS
    assert primary.identity["panel_sha256"] == _panel_digest(panel, frame["group_id"])
    assert primary.identity["run_id"] == "control-run"
    assert primary.directory == primary_dir
    assert primary.published_sv_loglik == 0.

    panels = _panels(frame)
    frames, _, common = fs._support(panels)
    assert 5 < len(common) < len(frame)
    for (method, support), case in by_case.items():
        if (method, support) == cases.PRIMARY_CASE:
            continue
        expected = frames[method] if support == "method_specific" else frames[method].loc[common]
        assert case.panel_sha256 == _panel_digest(option_panel(expected, OptionPanel), expected["group_id"])
        np.testing.assert_array_equal(case.panel.premium_over_forward, expected["premium_over_forward"].to_numpy())
        assert case.n_trades == len(expected) and case.n_wednesdays == expected.date.nunique()
        assert case.directory == tmp_path / "out" / f"{method}__{support}"
        assert case.published_sv_loglik is None
        identity = case.identity
        assert set(identity) - R7_IDENTITY_KEYS == {"forward_method", "support", "n_trades", "n_wednesdays",
                                                    "n_common_trades", "forward_amendment_sha256",
                                                    "case_source_sha256"}
        assert {key: identity[key] for key in R7_IDENTITY_KEYS - {"panel_sha256"}} == {
            key: primary.identity[key] for key in R7_IDENTITY_KEYS - {"panel_sha256"}}
        assert (identity["forward_method"], identity["support"]) == (method, support)
        assert identity["n_common_trades"] == len(common)
        assert set(identity["case_source_sha256"]) == set(cases.CASE_SOURCES)
    # Common support is one trade set for every forward.
    assert {by_case[method, "common"].n_trades for method in fs.METHODS} == {len(common)}
    assert fs.ROOT / fs.AMENDMENT in inputs


def test_primary_alone_skips_forward_panels_and_others_skip_table2(tmp_path, monkeypatch):
    frame = _frame()
    config_path, analysis, _, calls = _setup(tmp_path, monkeypatch, frame)
    _, selected, *_ = cases.load_cases(config_path, tmp_path, analysis, tmp_path / "out", [cases.PRIMARY_CASE])
    assert calls == [] and len(selected) == 1

    wrong_table2 = pd.DataFrame([dict(model="SV", n_trades=1, n_wednesdays=1, lnL=0.)]).set_index("model")
    config_path, analysis, _, calls = _setup(tmp_path / "b", monkeypatch, frame, table2=wrong_table2)
    _, selected, *_ = cases.load_cases(config_path, tmp_path, analysis, tmp_path / "out",
                                       [(fs.NEAREST, "method_specific"), (fs.PRIMARY, "common")])
    assert [case.n_trades for case in selected][0] == len(_panels(frame)[fs.NEAREST].panel)
    with pytest.raises(ValueError, match="Table 2"):
        cases.load_cases(config_path, tmp_path, analysis, tmp_path / "out", [cases.PRIMARY_CASE])


def test_forward_primary_panel_must_equal_the_r7_panel_and_small_supports_are_skipped(tmp_path, monkeypatch):
    frame = _frame()
    altered = _panels(frame)
    shifted = altered[fs.PRIMARY].panel.assign(premium_over_forward=lambda f: f.premium_over_forward + 1e-6)
    altered[fs.PRIMARY] = _result(shifted, len(frame))
    config_path, analysis, *_ = _setup(tmp_path, monkeypatch, frame, panels=altered)
    with pytest.raises(ValueError, match="differs from the R7 primary panel"):
        cases.load_cases(config_path, tmp_path, analysis, tmp_path / "out", [(fs.IV, "common")])

    sparse = _panels(frame)
    early = frame["date"].isin(frame["date"].unique()[:4])
    sparse[fs.PARITY] = _result(frame.loc[early], len(frame))
    config_path, analysis, *_ = _setup(tmp_path / "c", monkeypatch, frame, panels=sparse)
    _, selected, *_ = cases.load_cases(config_path, tmp_path, analysis, tmp_path / "out",
                                       [(fs.PARITY, "method_specific"), (fs.IV, "common")])
    assert [case.status for case in selected] == ["insufficient_sample", "insufficient_sample"]
    assert all(case.panel is None for case in selected)


def test_driver_runs_two_cases_in_one_pool_resumes_and_matches_r7_calibration(tmp_path, monkeypatch):
    for variable in cases.THREAD_VARIABLES:
        monkeypatch.setenv(variable, "1")
    frame = _frame()
    panel = option_panel(frame, OptionPanel)
    sv_loglik = fit(panel, "SV", compute_se=False).loglik
    config_path, analysis, *_ = _setup(tmp_path, monkeypatch, frame, sv_loglik=sv_loglik)
    legacy = tmp_path / "r7_calibration"
    r7.run(config_path, tmp_path, analysis, legacy, repetitions=2, limit=0)
    reference = read_checked(legacy / "observed.json")

    out = tmp_path / "cases"
    selected = [cases.PRIMARY_CASE, (fs.PARITY, "common")]
    rows = cases.run(config_path, tmp_path, analysis, out, selected, repetitions=2, workers=2)
    assert [row["status"] for row in rows] == ["ok", "ok"]
    primary_dir = out / f"{fs.PRIMARY}__method_specific"
    primary = read_checked(primary_dir / "observed.json")
    # Same identity and observed fit as r7_calibration: the directories are interchangeable.
    assert primary["identity"] == reference["identity"]
    assert primary["statistic_r7"] == pytest.approx(reference["statistic_r7"], rel=0, abs=1e-9)
    assert primary["svc_state"]["params"] == pytest.approx(reference["svc_state"]["params"], rel=1e-9)

    for method, support in selected:
        directory = out / f"{method}__{support}"
        observed_sha = r7.sha256(directory / "observed.json")
        for index in range(2):
            record = read_checked(directory / "draws" / f"{index:03d}.json")
            assert record["draw"] == index and record["identity_sha256"] == observed_sha
        summary = read_checked(directory / "r7_summary.json")
        assert summary["status"] == "ok" and summary["repetitions"] == 2
    table = pd.read_csv(out / cases.SUMMARY_TABLE)
    assert list(zip(table.method, table.support)) == selected
    parity_identity = read_checked(out / f"{fs.PARITY}__common" / "observed.json")["identity"]
    assert table.loc[1, "n_trades"] == parity_identity["n_trades"] and parity_identity["support"] == "common"
    manifest = json.loads((out / "manifest.json").read_text())
    for name, digest in manifest["output_sha256"].items():
        assert r7.sha256(out / name) == digest
    assert len([name for name in manifest["output_sha256"] if "/draws/" in name]) == 4
    assert manifest["input_sha256"]["data/cache/deribit_trades.parquet"] == "a" * 64
    assert manifest["thread_environment"] == dict.fromkeys(cases.THREAD_VARIABLES, "1")
    assert manifest["workers"] == 2

    # Resume: nothing is recomputed.
    stamps = {path: path.stat().st_mtime_ns for path in out.rglob("draws/*.json")}
    cases.run(config_path, tmp_path, analysis, out, selected, repetitions=2, workers=2)
    assert stamps == {path: path.stat().st_mtime_ns for path in out.rglob("draws/*.json")}
    with pytest.raises(ValueError, match="another panel, source or design"):
        cases.run(config_path, tmp_path, analysis, out, selected, repetitions=3, workers=1, limit=0)
    rows, record = cases.summarize_only(out, selected, 2)
    assert [row["status"] for row in rows] == ["ok", "ok"] and record["mode"] == "summarize_only"
    assert record["input_sha256"] == manifest["input_sha256"]
    assert record["thread_environment"] == manifest["thread_environment"] and record["workers"] == 2

    # Each driver accepts the other's primary checkpoints.
    r7.run(config_path, tmp_path, analysis, primary_dir, repetitions=2, limit=0)
    rows = cases.run(config_path, tmp_path, analysis, tmp_path / "other", [cases.PRIMARY_CASE], repetitions=2,
                     workers=1, limit=0, primary_dir=legacy)
    assert rows[0]["status"] == "incomplete" and rows[0]["completed_draws"] == 0


def test_thread_limits_precede_every_numeric_import():
    """The script guard must run before NumPy, pandas or any project module loads a BLAS pool."""
    tree = ast.parse(Path(cases.__file__).read_text(encoding="utf-8"))
    body = tree.body
    guard = next(index for index, node in enumerate(body) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "__name__ == '__main__'" and "THREAD_VARIABLES" in ast.unparse(node))
    stdlib = {"argparse", "concurrent", "dataclasses", "fcntl", "heapq", "json", "os", "pathlib", "time"}
    for index, node in enumerate(body):
        if isinstance(node, ast.ImportFrom):
            modules = {"." * node.level + (node.module or "")}
        elif isinstance(node, ast.Import):
            modules = {alias.name for alias in node.names}
        else:
            continue
        if index < guard:
            assert {name.split(".")[0] for name in modules} <= stdlib, modules
    assert ast.unparse(body[guard]).count("setdefault") == 1
    assert set(cases.THREAD_VARIABLES) == {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                           "VECLIB_MAXIMUM_THREADS"}


PROBE = """
import importlib.abc, json, os, runpy, sys
names = {names!r}
seen = {{}}

class Probe(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "numpy" and name not in seen:
            seen[name] = {{v: os.environ.get(v) for v in names}}
        return None

sys.meta_path.insert(0, Probe())
sys.argv = ["r7_forward_cases", "--help"]
try:
    runpy.run_module("src.r7_forward_cases", run_name="__main__", alter_sys=True)  # what python -m does
except SystemExit:
    pass
print(json.dumps(seen["numpy"]))
"""


def test_script_sets_unset_thread_limits_before_numpy_and_keeps_explicit_ones():
    environment = {key: value for key, value in os.environ.items() if key not in cases.THREAD_VARIABLES}
    environment["OMP_NUM_THREADS"] = "3"
    root = Path(cases.__file__).resolve().parents[1]
    probe = subprocess.run([sys.executable, "-c", PROBE.format(names=cases.THREAD_VARIABLES)], cwd=root,
                           env=environment, capture_output=True, text=True, timeout=120)
    assert probe.returncode == 0, probe.stderr
    # The environment NumPy (and every pool worker, which inherits it) sees when it first loads.
    assert json.loads(probe.stdout.strip().splitlines()[-1]) == {
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}

    # Imported as a module (tests, other drivers), it leaves the environment alone.
    imported = subprocess.run(
        [sys.executable, "-c", "import json, os, src.r7_forward_cases as c;"
                               "print(json.dumps(c.thread_environment()))"],
        cwd=root, env=environment, capture_output=True, text=True, timeout=120)
    assert imported.returncode == 0, imported.stderr
    assert json.loads(imported.stdout.strip().splitlines()[-1]) == {
        "OPENBLAS_NUM_THREADS": None, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": None, "VECLIB_MAXIMUM_THREADS": None}
