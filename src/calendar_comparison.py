"""Compare completed historical and original-calendar WP4 estimates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def estimates(run):
    manifest = json.loads((run / "analysis_manifest.json").read_text())

    def rows(name):
        source = run / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["outputs"][name]:
            raise ValueError(f"{source} differs from its fitted-run manifest")
        with source.open() as handle:
            return list(csv.DictReader(handle))

    models = {r["model"]: r for r in rows("table2.csv")}
    if len(models) != 5 or any(row["status"] != "ok" for row in models.values()):
        raise ValueError(f"Five converged models are required in {run}")
    values = {row["key"]: row["raw"] or row["value"] for row in rows("speech_values.csv")}
    calibration, = rows("panel_calibration.csv")
    sv, jump, dvjd = (models[m] for m in ("SV", "SVJD", "DVJD"))
    return {
        "trades": int(sv["n_trades"]), "observed_wednesdays": int(sv["n_wednesdays"]),
        "atm_calibration_trades": int(calibration["n_calibration_trades"]),
        "atm_volatility": float(calibration["sigma_atm"]),
        "model_order_by_pseudo_loglik": " < ".join(sorted(models, key=lambda m: float(models[m]["lnL"]))),
        "sv_minus_dvjd_pseudo_loglik": float(sv["lnL"]) - float(dvjd["lnL"]),
        "svjd_reduction_in_sse_vs_sv_pct": 100 * (1 - float(jump["sse"]) / float(sv["sse"])),
        "sv_sigma_v_options": float(sv["sigma_v"]),
        "sv_sigma_v_series": float(values["us.sv.sigma_v_series"]),
        "sv_sigma_v_ratio": float(values["us.sv.ratio"]),
        "completed_weekly_draws_sv": int(float(sv["bootstrap_successful"])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("historical", "control", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    history, control = estimates(args.historical), estimates(args.control)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "all_available_history", "original_two_year_control"])
        writer.writerows((metric, value, control[metric]) for metric, value in history.items())
