"""Preserve the historical primary R7 observed fit without calibrating a p-value."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from . import cuda_cli
from .analysis_panel import load_analysis_panel
from .btc_jump_inference import _panel_digest
from .cuda_estimate import cuda_projection, device_metadata
from .estimate import OptionPanel, _PreparedPanel, fit
from .fit_progress import write_checked
from .forward_sensitivity import PRIMARY
from .historical_design import HISTORICAL_CACHE, HISTORICAL_CONFIG
from .joint_fit import _joint_sv_pair, _lr
from .pricing_checks import table1_checks
from .run_analysis import (
    ROOT, option_panel, sha256, verify_archive, verify_forward_audit, verify_preregistration, verify_simulations,
)
from .vol_timeseries import fit_cir


def fit_observed(directory, benchmark, destination):
    config_path = ROOT / HISTORICAL_CONFIG
    config = yaml.safe_load(config_path.read_bytes())
    cache = ROOT / HISTORICAL_CACHE
    inputs = verify_preregistration(config_path, ROOT)
    inputs |= verify_archive(cache, config["sample"], config_path)
    inputs |= verify_forward_audit(directory / "forward_audit", cache, ROOT, config_path)
    simulations, _ = verify_simulations(ROOT / "results/btc_20261204/simulations", config, config_path, ROOT)
    inputs |= simulations
    analysis_manifest = directory / "analysis_manifest.json"
    provenance = directory / "cuda_provenance.json"
    inputs.update({analysis_manifest, benchmark, provenance, Path(__file__).resolve(), *(
        ROOT / "src" / name for name in (
            "analysis_panel.py", "btc_jump_inference.py", "cuda_cli.py", "cuda_estimate.py", "estimate.py",
            "forward_sensitivity.py", "joint_fit.py", "pricing.py", "run_analysis.py", "vol_timeseries.py",
        )
    )})
    hashes = {path: sha256(path) for path in sorted(inputs)}
    analysis = json.loads(analysis_manifest.read_bytes())
    primary_audit = directory / "forward_audit/manifest.json"
    if (analysis["run_id"] != directory.name
            or analysis["input_sha256"][config_path.relative_to(ROOT).as_posix()] != hashes[config_path]
            or analysis["input_sha256"][primary_audit.relative_to(ROOT).as_posix()] != hashes[primary_audit]):
        raise ValueError("The historical fit, audit or model configuration do not match")
    rows = table1_checks()
    if len(rows) != 25 or not all(row["within_tolerance"] for row in rows):
        raise ValueError("WP1 benchmark failed")
    marker = json.loads(provenance.read_bytes())
    device = marker["settings"]["device"]
    settings, hardware = cuda_cli._validated_settings(benchmark.read_bytes(), device)
    if (marker["settings"] != settings or marker["validation_sha256"] != hashes[benchmark]
            or marker["hardware"] != device_metadata(device)
            or any(hardware.get(key) != value for key, value in marker["hardware"].items())):
        raise ValueError("The validated FP64 CUDA backend differs from the historical run")
    frame = load_analysis_panel(cache, config_path, forward_method=config["sample"]["forward"]["primary"]).panel
    panel = option_panel(frame, OptionPanel)
    prepared = _PreparedPanel(panel)
    dt = np.diff(prepared.days).astype(int) / config["sample"]["year_basis_days"]
    digest = _panel_digest(panel, frame["group_id"])
    print(f"Verified primary R7 panel {digest}: {len(frame)} trades, {prepared.ndays} Wednesdays", flush=True)
    with cuda_projection(**settings) as dispatch:
        cuda_cli._limit_memory(marker["memory_per_process_mib"])
        now = perf_counter()
        option = fit(panel, "SV", compute_se=False)
        if not option.success or not np.isfinite(option.loglik):
            raise ValueError("The primary option-only SV warm start did not converge")
        try:
            series = fit_cir(option.variance, dt, compute_se=False)
        except ValueError:
            series = None
        print(f"Primary SV warm start, loglik {option.loglik:.10f}, elapsed {perf_counter() - now:.1f} s", flush=True)
        svc, free = _joint_sv_pair(prepared, option, series, dt, maxiter=550)
        statistic = _lr(svc, free)
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise ValueError("The observed fit inputs changed during execution")
    result = {
        "status": "observed_unbootstrapped" if np.isfinite(statistic) else "observed_fit_unresolved",
        "run_id": directory.name,
        "method": PRIMARY,
        "support": "method_specific",
        "panel_sha256": digest,
        "quotes": len(frame),
        "wednesdays": prepared.ndays,
        "statistic_r7": float(statistic) if np.isfinite(statistic) else None,
        "fits": [{"model": value.model, "option_loglik": float(value.option_loglik),
                  "cir_loglik": float(value.cir_loglik), "joint_loglik": float(value.loglik),
                  "success": value.success, "iterations": value.niter, "message": value.message}
                 for value in (svc, free) if np.isfinite(value.loglik)],
        "cuda_dispatch": dict(dispatch),
        "bootstrap_draws_in_this_run": 0,
        "elapsed_seconds": perf_counter() - now,
        "input_sha256": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): value
                         for path, value in hashes.items()},
    }
    write_checked(destination, result)
    print(f"Wrote {destination}: R7 observed LR {result['statistic_r7']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    fit_observed(options.analysis_dir.resolve(), options.benchmark.resolve(), options.output.resolve())


if __name__ == "__main__":
    main()
