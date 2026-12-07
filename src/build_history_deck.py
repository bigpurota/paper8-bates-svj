"""Build the English defense from verified historical aggregates without market downloads."""

import argparse
from decimal import Decimal
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from src.build_docs import (
    LATEX_LITERAL, FORWARD_LABELS, PLACEHOLDER, archive_iv_values, decision_p_text, format_latex, forward_audit_values,
    forward_variant_sentence, forward_variants, latex_macros, load_yaml, missing_values,
    null_simulation_values, numeric, paper_values, pricing_table, primary_constrained_values,
    primary_sensitivity_metrics, read_comparisons, read_csv, read_metadata, speech_variant,
    timeseries_values,
)
from src.historical_design import COMPARISON_CONFIG, HISTORICAL_CONFIG, HISTORICAL_LABEL
from src.fit_progress import read_checked
from src.run_analysis import verify_preregistration
from src.run_manifest import ROOT, run_dir, sha256


# Greek letters in generated sentences; the Latin Modern Sans text font has no Greek glyphs.
LATEX_LITERAL.update({"σ": r"$\sigma$", "β": r"$\beta$", "λ": r"$\lambda$", "δ": r"$\delta$", "α": r"$\alpha$"})

SPEECH = ROOT / "docs/presentation/history_speech.md"
QA = ROOT / "docs/presentation/history_qa.md"
DESIGN = ROOT / HISTORICAL_CONFIG
COMPARISON = ROOT / COMPARISON_CONFIG
RESULTS = ROOT / "results"


class Evidence:
    def __init__(self):
        self.hashes = {}

    def record(self, path, expected=None):
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"{path} differs from its manifest")
        if self.hashes.setdefault(path, digest) != digest:
            raise ValueError(f"{path} changed while building the defense")
        return path

    def json(self, path):
        return json.loads(self.record(path).read_text(encoding="utf-8"))

    def outputs(self, directory, manifest, *names, key="outputs"):
        for name in names:
            self.record(directory / name, manifest[key][name])

    def recorded_inputs(self):
        return {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest
                for path, digest in sorted(self.hashes.items())}


def bound_to(manifest, path):
    return manifest["input_sha256"].get(path.relative_to(ROOT).as_posix()) == sha256(path)


def rows(path, key, required, **kwargs):
    records = read_csv(path, {key, *required}, **kwargs)
    by_key = {row[key]: row for row in records}
    if len(records) != len(by_key):
        raise ValueError(f"Duplicated {key} in {path}")
    return by_key


def market(evidence, directory, design):
    path = directory / "analysis_manifest.json"
    manifest = evidence.json(path)
    audit = directory / "forward_audit/manifest.json"
    if (manifest["run_id"] != directory.name or not bound_to(manifest, design)
            or not bound_to(manifest, audit)):
        raise ValueError(f"{path} does not match the requested run, configuration or audit")
    evidence.record(audit)
    evidence.outputs(directory, manifest, "table2.csv", "table5.csv", "table4.csv", "table4_stability.csv",
                     "panel_calibration.csv", "speech_values.csv", "figure3_comparison.pdf", "paper_vs_us.csv")
    fits = rows(directory / "table2.csv", "model", {"n_trades", "n_wednesdays", "lnL", "sse", "status"})
    if set(fits) != {"BS", "DV", "DVJD", "SV", "SVJD"} or any(row["status"] != "ok" for row in fits.values()):
        raise ValueError(f"{path} does not contain all five completed market fits")
    panel_dims = {(int(row["n_trades"]), int(row["n_wednesdays"])) for row in fits.values()}
    (n, weeks), = panel_dims
    entries = rows(directory / "speech_values.csv", "key", {"value", "raw"}, allow_empty={"raw"})
    values = {key: row["value"] for key, row in entries.items()}
    raw = {key: row["raw"] or values[key] for key, row in entries.items()}
    table5 = read_csv(directory / "table5.csv", {"model", "parameter", "options", "series"},
                      allow_empty={"options", "series"})
    sv = {row["parameter"]: row for row in table5 if row["model"] == "SV"}
    atm, = read_csv(directory / "panel_calibration.csv", {"sigma_atm", "n_calibration_trades"})
    ratio = numeric(sv["sigma_v"], "options") / numeric(sv["sigma_v"], "series")
    if n != numeric(raw, "us.n_trades") or weeks != numeric(raw, "us.n_wednesdays"):
        raise ValueError(f"{path} and speech values report different panel sizes")
    return manifest, fits, sv, atm, ratio, values, raw


def table(title, data, widths="lXX"):
    lines = [rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{widths}@{{}}}}", r"\toprule",
             " & ".join(map(format_latex, title)) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(format_latex, row)) + r" \\" for row in data)
    return "\n".join([*lines, r"\bottomrule", r"\end{tabularx}", ""])


def specification(calendar, *, currency="BTC", window="primary", forward="primary_index_times_basis",
                  support="method_specific", estimator="ols"):
    """One fitted panel design; the same design reached from two result files is the same specification."""
    return calendar, currency, window, forward, support, estimator


def specification_values(specs):
    """How many distinct panel designs were fitted with the option models (slide 13, README)."""
    if specification("historical") not in specs or specification("control") not in specs:
        raise ValueError("The specification count must include both primary panels")
    by_calendar = {calendar: sum(spec[0] == calendar for spec in specs) for calendar in ("historical", "control")}
    if sum(by_calendar.values()) != len(specs):
        raise ValueError("Unknown calendar in the specification count")
    return {"spec.count": f"{len(specs)}", "spec.count.history": f"{by_calendar['historical']}",
            "spec.count.control": f"{by_calendar['control']}"}


def forward_point_values(evidence, directory, values, specs=None):
    stage = directory / "forward_points"
    manifest_path = stage / "manifest.json"
    values["history.forward.speech"] = "The point-estimate comparison across four forwards is pending."
    values["history.forward.headline"] = values["history.forward.speech"]
    values["history.forward.short"] = ""
    if not manifest_path.is_file():
        return ""
    manifest = evidence.json(manifest_path)
    if not all(bound_to(manifest, path) for path in (
            DESIGN, directory / "analysis_manifest.json", directory / "forward_audit/manifest.json")):
        raise ValueError(f"{manifest_path} belongs to another panel")
    evidence.outputs(stage, manifest, "r3_r6.csv", key="output_sha256")
    raw = read_csv(stage / "r3_r6.csv", {
        "id", "method", "support", "trades", "wednesdays", "metric", "value", "status",
    })
    metrics = {(row["method"], row["support"], row["id"], row["metric"]): row for row in raw}
    if len(metrics) != len(raw) or any(row["status"] != "ok" for row in raw):
        raise ValueError("Forward point estimates contain repeated or unresolved results")
    ordering = "ascending_pseudo_loglikelihood_order"
    ranking = {(method, support): metrics[method, support, "R3", ordering] for method in FORWARD_LABELS
               for support in ("method_specific", "common")}
    if specs is not None:
        specs.update(specification("historical", forward=method, support=support) for method, support in ranking)
    sizes = {(int(row["trades"]), int(row["wednesdays"])) for (_, support), row in ranking.items()
             if support == "common"}
    (trades, weeks), = sizes
    if trades != manifest["common_trades"]:
        raise ValueError("Forward point estimates disagree on the common sample")
    common = [ranking[method, "common"]["value"] for method in FORWARD_LABELS]
    deltas = {key: numeric(metrics[*key, "R4", "sv_minus_dvjd_pseudo_loglikelihood"], "value") for key in ranking}
    ratios = {key: numeric(metrics[*key, "R5", "sigma_v_ratio"], "value") for key in ranking}
    common_ratios = [ratios[method, "common"] for method in FORWARD_LABELS]
    primary = next(iter(FORWARD_LABELS))
    own = ranking[primary, "method_specific"]
    percentage = trades / int(own["trades"])
    agreement = all(order == common[0] for order in common[1:])
    paper_order = "BS < DV < DVJD < SV < SVJD"
    summary = (
        "On those trades every forward gives Bates's model order."
        if agreement and common[0] == paper_order
        else "On those trades all four forwards give the same order." if agreement
        else "On those trades the model order varies across forwards."
    )
    values["history.forward.short"] = (f"Forward check: {trades:,} trades on {weeks} Wednesdays priced by all four "
                                       f"forwards.")
    values["history.forward.common_trades"] = f"{trades:,}"
    values["history.forward.headline"] = f"{values['history.forward.short']} {summary}"
    ratio_sentence = f"On those shared trades the option-to-series ratio ranges from {min(common_ratios):.3f} to {max(common_ratios):.3f}."
    fixed_proxy = deltas[primary, "method_specific"] < 0 < deltas[primary, "common"]
    sample_sentence = ("The primary forward puts DVJD ahead of SV on its own wider sample. "
                       "Restricting trades reverses that order with the forward held fixed." if fixed_proxy else "")
    own = {method: ratios[method, "method_specific"] for method in FORWARD_LABELS}
    weakest = min(own, key=own.get)
    others = [method for method in FORWARD_LABELS if method != weakest]

    def sigma(method, which):
        return numeric(metrics[method, "method_specific", "R5", f"{which}_sigma_v"], "value")

    weak_row = ranking[weakest, "method_specific"]
    values["history.forward.own_ratios"] = ", ".join(f"{own[method]:.2f}" for method in FORWARD_LABELS)
    values["history.forward.weakest"] = FORWARD_LABELS[weakest]
    values["history.forward.weakest_ratio"] = f"{own[weakest]:.2f}"
    values["history.forward.weakest_weeks"] = f"{int(weak_row['wednesdays'])}"
    values["history.forward.weakest_text"] = (
        f"The {FORWARD_LABELS[weakest]} forward's own-support ratio {own[weakest]:.2f} comes with its wider "
        f"{int(weak_row['wednesdays'])}-Wednesday sample: options give σv {sigma(weakest, 'option'):.2f} (primary "
        f"{sigma(primary, 'option'):.2f}), its weekly series {sigma(weakest, 'series'):.2f} (primary "
        f"{sigma(primary, 'series'):.2f}).")
    values["history.forward.own_ratio_sentence"] = (
        f"On each forward's own support the option-to-series ratio is "
        f"{', '.join(f'{own[method]:.2f}' for method in others[:-1])} and {own[others[-1]]:.2f} for the "
        f"{', '.join(FORWARD_LABELS[method] for method in others[:-1])} and {FORWARD_LABELS[others[-1]]} forwards, "
        f"but only {own[weakest]:.2f} for the {FORWARD_LABELS[weakest]} forward, whose {int(weak_row['trades']):,} trades "
        f"span {int(weak_row['wednesdays'])} Wednesdays. Its options give a volatility of variance of "
        f"{sigma(weakest, 'option'):.2f}, close to the primary {sigma(primary, 'option'):.2f}, while its weekly series "
        f"gives {sigma(weakest, 'series'):.2f} against {sigma(primary, 'series'):.2f}; so the drop comes with the "
        f"wider sample, not with the forward alone.")
    values["history.forward.speech_short"] = (
        f"{values['history.forward.headline']} {ratio_sentence} On each forward's own support it is "
        f"{', '.join(f'{own[method]:.2f}' for method in others[:-1])} and {own[others[-1]]:.2f}, but {own[weakest]:.2f} for the "
        f"{FORWARD_LABELS[weakest]} forward, whose wider {int(weak_row['wednesdays'])}-Wednesday sample has a far more "
        f"volatile weekly series.")
    values["history.forward.speech"] = (
        f"{values['history.forward.headline']} That intersection is {percentage:.2%} of the primary panel. "
        f"{ratio_sentence} {sample_sentence} {values['history.forward.own_ratio_sentence']}"
    ).rstrip()
    return table(("Forward", "Own support: trades / weeks / SV – DVJD / ratio", "Shared SV – DVJD / ratio"), [
        (label, f"{int(ranking[method, 'method_specific']['trades']):,} / {int(ranking[method, 'method_specific']['wednesdays'])}"
                f" / {deltas[method, 'method_specific']:+,.1f} / {ratios[method, 'method_specific']:.2f}",
         f"{deltas[method, 'common']:+.1f} / {ratios[method, 'common']:.3f}") for method, label in FORWARD_LABELS.items()
    ])


def conditional_jump_bound(evidence, root, repetitions, fitted_sv, n_weeks):
    """Verify the portable bound alongside its source checkpoint and recompute its count."""
    bound_path = root / "null_p_upper_bound.json"
    snapshot_path = root / "null_snapshot.json"
    bound, snapshot = (read_checked(evidence.record(path)) for path in (bound_path, snapshot_path))
    for key in ("panel_sha256", "stock_key"):
        if bound["initial"][key] != snapshot[key]:
            raise ValueError(f"{bound_path} does not match the null snapshot")
    if (bound["status"] != "conditional_upper_bound" or snapshot["status"] != "draw_checkpoint_only"
            or bound["checkpoint"] != snapshot["checkpoint"]
            or bound["initial"]["q0_point_sha256"] != snapshot["point_sha256"]
            or bound["initial"]["stock_source_sha256"] != snapshot["source_sha256"]["src/btc_jump_inference.py"]):
        raise ValueError(f"{bound_path} has mismatching checkpoint identities")
    evidence.outputs(root, snapshot, "null_draws.csv", "observed_null_fit.csv", "null_variance.csv")
    fit, = read_csv(root / "observed_null_fit.csv", {"loglik", "share_fixed"})
    if (numeric(fit, "share_fixed") != 0
            or not math.isclose(float(fit["loglik"]), fitted_sv, rel_tol=0, abs_tol=0.005)
            or len(read_csv(root / "null_variance.csv", {"date", "variance"})) != n_weeks
            or sha256(root / "null_draws.csv") != snapshot["checkpoint"]["sha256"]):
        raise ValueError(f"{bound_path} does not match the historical SV panel")
    draws = read_csv(root / "null_draws.csv", {"replication", "share_fixed", "lr"}, allow_empty={"lr"})
    observed_lr = float(bound["initial"]["observed_initial_lr"])
    tolerance = float(bound["threshold_tolerance"])
    valid = [float(row["lr"]) for row in draws if row["lr"] and math.isfinite(float(row["lr"]))]
    failures = repetitions - len(valid)
    larger = sum(lr >= observed_lr - tolerance for lr in valid)
    numerator, denominator = 1 + failures + larger, 1 + repetitions
    expected = {"repetitions": repetitions, "completed": len(valid), "failures": failures,
                "exceedances_at_initial_lr": larger, "p_upper_bound": numerator / denominator}
    if (len(draws) != repetitions or [int(row["replication"]) for row in draws] != list(range(1, denominator))
            or any(float(row["share_fixed"]) != 0 for row in draws)
            or not math.isfinite(observed_lr) or observed_lr < 0 or tolerance != 1e-8
            or any(bound[key] != value for key, value in expected.items())):
        raise ValueError(f"{bound_path} does not reproduce from the archived draws")
    if bound["minimum_completion_met"] is not True:
        return None
    return numerator, denominator


def archived_jump_bound(evidence, root, repetitions, fitted_sv):
    """Recompute the conditional bound from the archived worker part kept after the server release."""
    from src.btc_jump_null_archive import STATUS, LOGLIK_TOLERANCE
    from src.btc_jump_inference import LR_TOLERANCE, MIN_COMPLETION

    path = root / "archived_null_bound.json"
    bound = read_checked(evidence.record(path))
    evidence.outputs(root, bound, "null_draws.csv", "worker_part.json", "initial_observed_lr.json",
                     "observed_grid_identity.json")
    receipt = read_checked(root / "worker_part.json")
    initial = read_checked(root / "initial_observed_lr.json")
    if (bound["status"] != STATUS or receipt != bound["worker_receipt"] or sha256(root / "null_draws.csv") != receipt["sha256"]
            or receipt["point_sha256"] != initial["q0_point_sha256"] or bound["config_sha256"] != sha256(DESIGN)
            or bound["stock_source_sha256"] != sha256(ROOT / "src/btc_jump_inference.py")
            or not math.isclose(float(initial["observed_sv_loglik"]), fitted_sv, rel_tol=0, abs_tol=LOGLIK_TOLERANCE)):
        raise ValueError(f"{path} does not match its archived worker part or the historical SV fit")
    draws = read_csv(root / "null_draws.csv", {"replication", "share_fixed", "lr", "restricted_success", "free_success"})
    observed_lr = float(initial["observed_initial_lr"])
    good = [float(row["lr"]) for row in draws if row["restricted_success"] == "True" and row["free_success"] == "True"
            and math.isfinite(float(row["lr"]))]
    failures = repetitions - len(good)
    larger = sum(lr >= observed_lr - LR_TOLERANCE for lr in good)
    numerator, denominator = 1 + failures + larger, 1 + repetitions
    if (len(draws) != repetitions or [int(row["replication"]) for row in draws] != list(range(1, denominator))
            or any(float(row["share_fixed"]) != 0 for row in draws)
            or bound["exceedances_at_initial_lr"] != larger or bound["failures"] != failures
            or bound["p_upper_bound_fraction"] != f"{numerator}/{denominator}"):
        raise ValueError(f"{path} does not reproduce from the archived draws")
    if len(good) < math.ceil(MIN_COMPLETION * repetitions):
        return None
    return numerator, denominator, observed_lr, larger, len(good)


def recovery_failure_sentence(recovery):
    """Why the constrained BTC jump size is not reported, with the known-truth counts when they exist."""
    economic = recovery.get("sv_economic_exceedance", {}).get("constrained", {})
    coverage = recovery.get("coverage", {})
    if not economic.get("n") or not {"lambda", "delta"} <= coverage.keys():
        return "Constrained BTC jump size remains unidentified because simulation recovery failed."
    limit = recovery.get("rules", {}).get("max_null_economic_exceedance_fraction")
    limit_text = f" (limit {limit:.0%})" if isinstance(limit, (int, float)) else ""
    lam, delta = coverage["lambda"], coverage["delta"]
    return (f"Constrained BTC jump size remains unidentified: with no jumps in the simulated truth, the constrained "
            f"model still reports sizeable jumps in {economic['events']}/{economic['n']} panels{limit_text}, although "
            f"it recovers jump intensity and size in {lam['events']}/{lam['n']} and {delta['events']}/{delta['n']} panels with jumps.")


def inference(evidence, directory, config, values, raw, recovery, bound_dir, fitted_sv):
    status = {"svc": "pending", "btc_jump": "pending", "speech_variant": None}
    values.update({
        "us.lr.svc.p": "pending",
        "us.jump.test_sentence": "The separate BTC jump-presence test is pending.",
        "us.jump.size_sentence": (
            recovery_failure_sentence(recovery) if recovery.get("size_identification_status") == "failed"
            else "The constrained BTC jump size awaits both identification gates."
        ),
        "us.jump.profile_sentence": "The BTC jump-share profile is pending.",
        "us.jump.null_summary": "pending",
        "us.jump.free_share_sentence": "The observed BTC jump-share comparison is pending.",
        "us.answer_sentence": "Option-implied variance is more volatile than its weekly series suggests. The joint restriction test is pending.",
    })
    sensitivity = directory / "forward_sensitivity"
    stage = sensitivity / "manifest.json"
    primary = {}
    if stage.is_file():
        record = evidence.json(stage)
        if record.get("sample_design") != HISTORICAL_LABEL or not all(
                bound_to(record, path) for path in (DESIGN, directory / "forward_audit/manifest.json")):
            raise ValueError(f"{stage} belongs to another panel")
        evidence.outputs(sensitivity, record, "r3_r9.csv", "variants.csv")
        primary = primary_sensitivity_metrics(directory)
        p = primary.get(("R7", "svc_p"))
        if p is not None:
            threshold = Decimal(str(config["speech"]["variant_a"]["p_max_exclusive"]))
            text = decision_p_text(p, threshold)
            values["us.lr.svc.p"], raw["us.lr.svc.p"] = f"p = {text}", str(p)
            variant = speech_variant(values, raw, config)
            status.update(svc="calibrated", speech_variant=variant, svc_p=str(p))
            values["us.answer_sentence"] = (
                "The joint SVC test rejects equality. Option-implied volatility of variance exceeds the weekly-series estimate."
                if variant == "A" else "The historical panel does not meet the two preset criteria for the Bates SVC result."
            )
    values["iv.variants"] = forward_variant_sentence(forward_variants(directory)) if stage.is_file() else (
        "Historical panel: joint tests by forward not run (R3–R6 points only). "
        "Two-year control: R7 by forward in B6c; R9 for the primary forward."
    )
    jump_dir = directory / "btc_jump_inference"
    stage = jump_dir / "manifest.json"
    if stage.is_file():
        record = evidence.json(stage)
        if (record.get("sample_design") != HISTORICAL_LABEL or record["run_id"] != directory.name
                or not all(bound_to(record, path) for path in (DESIGN, directory / "forward_audit/manifest.json"))):
            raise ValueError(f"{stage} belongs to another panel")
        evidence.outputs(jump_dir, record, "jump_inference.json")
        jump = evidence.json(jump_dir / "jump_inference.json")
        if jump.get("status") == "ok" and jump.get("calibration_source") == "observed_btc_panel":
            if jump["config_sha256"] != sha256(DESIGN):
                raise ValueError(f"{stage} has a different historical design")
            p_value = numeric({"p": str(jump["p_value"])}, "p")
            cutoff = Decimal(str(config["reporting"]["jump_test_alpha"]))
            reject = p_value < cutoff
            if not 0 <= p_value <= 1 or jump.get("jump_test_rejects") is not reject:
                raise ValueError(f"{stage} reports an inconsistent jump test")
            status.update(btc_jump="calibrated", btc_jump_p=str(p_value))
            action = "rejects" if reject else "does not reject"
            values["us.jump.test_sentence"] = (
                f"The separate BTC bootstrap {action} zero jump intensity (p = {decision_p_text(p_value, cutoff)})."
            )
            if recovery.get("size_identification_status") == "passes":
                constrained = primary_constrained_values(primary)
                values["us.jump.size_sentence"] = "The constrained BTC jump size remains unreported."
                if reject and recovery.get("constrained_size_recovery_passes") is True and {
                        "us.svjdc.lam", "us.svjdc.delta"} <= constrained.keys():
                    values["us.jump.size_sentence"] = (
                        f"The constrained model estimates {constrained['us.svjdc.lam']} jumps per year "
                        f"with {constrained['us.svjdc.delta']} dispersion."
                    )
    if status["btc_jump"] == "pending" and bound_dir is not None:
        repetitions = config["reporting"]["calibration"]["repetitions"]
        bound = conditional_jump_bound(evidence, bound_dir, repetitions, fitted_sv, int(raw["us.n_wednesdays"]))
        if bound is not None:
            numerator, denominator = bound
            values["us.jump.test_sentence"] = (
                f"The BTC bootstrap has a conditional upper bound p ≤ {numerator}/{denominator}, "
                "assuming successful final inference on the frozen CPU panel."
            )
            status.update(btc_jump="conditional_upper_bound", btc_jump_p_upper=f"{numerator}/{denominator}")
    values["bound.repetitions"] = f"{config.get('reporting', {}).get('calibration', {}).get('repetitions', 'the registered')}"
    archived = directory / "btc_jump_null_archive"
    if status["btc_jump"] == "pending" and bound_dir is None and (archived / "archived_null_bound.json").is_file():
        repetitions = config["reporting"]["calibration"]["repetitions"]
        bound = archived_jump_bound(evidence, archived, repetitions, fitted_sv)
        if bound is not None:
            numerator, denominator, observed_lr, larger, completed = bound
            cutoff = Decimal(str(config["reporting"]["jump_test_alpha"]))
            action = "rejects" if Decimal(numerator) / Decimal(denominator) < cutoff else "does not reject"
            values["us.jump.test_sentence"] = (
                f"The separate BTC bootstrap {action} zero jump intensity: LR {observed_lr:,.0f}, "
                f"{larger} of {completed} fitted-SV null draws as large, conditional p ≤ {numerator}/{denominator}."
            )
            status.update(btc_jump="conditional_upper_bound", btc_jump_p_upper=f"{numerator}/{denominator}")
            values["us.jump.null_summary"] = (f"{larger} of {completed} null LRs reach the observed {observed_lr:,.0f}, "
                                              f"conditional p ≤ {numerator}/{denominator}")
            shares = read_checked(archived / "archived_null_bound.json")["null_free_share_quantiles"]
            values["us.jump.free_share_sentence"] = (
                f"Under BTC-fitted SV, free-SVJD jump shares have median {shares['q50']:.1%} and 95th percentile "
                f"{shares['q95']:.1%} across {completed} null draws.")
            values["us.jump.profile_sentence"] = (
                "The jump-share profile was not computed before the server release, so BTC jump size stays unreported.")
    values["us.jump.presence_sentence"] = values["us.jump.test_sentence"]
    return status


def u1_text(tests, critical=1.96):
    """Slide and speech sentences for U1 from the band tests: significance decides, not the MAE ordering."""
    def bands(selected):
        names = list(selected)
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def stats(selected):
        return ", ".join(f"{abs(tests[band]['t']):.1f}" for band in selected)

    sv = [band for band, test in tests.items() if test["t"] <= -critical]
    svjd = [band for band, test in tests.items() if test["t"] >= critical]
    neither = [band for band in tests if band not in sv + svjd]
    short = [band for band in tests if int(band.split("–")[0]) < 7]
    short_sv = [band for band in short if tests[band]["t"] < 0]
    sv_text = f"SV is closer at {bands(sv)} days (|t| = {stats(sv)})" if sv else "SV is never significantly closer"
    svjd_text = (f"SVJD is closer at {bands(svjd)} days (t = {stats(svjd)})" if svjd
                 else "SVJD is never significantly closer")
    none_text = (f"No significant difference at {bands(neither)} days "
                 f"(|t| ≤ {max(abs(tests[band]['t']) for band in neither):.1f})." if neither else "")
    return {
        "history.u1.short_result": f"{sv_text}. {svjd_text}",
        "history.u1.long_result": none_text,
        "history.u1.short_sv": (f"SV has the smaller error in {len(short_sv)} of {len(short)} bands below seven days "
                                f"({bands(short_sv)})" if short_sv else "SV is not closer below seven days"),
        "history.u1.t_note": "t: paired |kurtosis error| SV minus SVJD, clustered by date and expiry",
    }


def upgrade_values(evidence, directory, history, values):
    u1 = RESULTS / "wp5-u1-historical"
    manifest = evidence.json(u1 / "u1_manifest.json")
    if (manifest["wp4_run_id"] != directory.name
            or manifest["inputs"]["analysis_manifest.json"] != sha256(directory / "analysis_manifest.json")):
        raise ValueError("The U1 maturity result refers to another historical fit")
    evidence.outputs(u1, manifest, "maturity_profile.csv", "maturity_excess_kurtosis.pdf", "expiry_moments.csv")
    profiles = rows(u1 / "maturity_profile.csv", "maturity_band", {
        "common_strips", "wide_common_strips", "common_market_excess_kurtosis",
        "common_flat_iv_excess_kurtosis", "sv_excess_kurtosis_mae", "svjd_excess_kurtosis_mae"})
    paired = sum(int(row["common_strips"]) for row in profiles.values())
    wide = sum(int(row["wide_common_strips"]) for row in profiles.values())
    tests = u1_band_tests(read_csv(u1 / "expiry_moments.csv", {
        "status", "date", "expiry", "maturity_days", "market_excess_kurtosis", "sv_strip_excess_kurtosis",
        "svjd_strip_excess_kurtosis"}, allow_empty={"maturity_days", "market_excess_kurtosis",
                                                    "sv_strip_excess_kurtosis", "svjd_strip_excess_kurtosis"}))
    if sum(test["n"] for test in tests.values()) != paired or set(tests) != set(profiles):
        raise ValueError("The U1 strip tests do not use the common strips of the maturity profile")
    values.update(u1_text(tests))
    short = profiles["0–2"]
    values.update({
        "history.u1.levels": (f"Market excess kurtosis {numeric(short, 'common_market_excess_kurtosis'):.2f} at 0–2 days "
                              f"and {numeric(profiles['183–365'], 'common_market_excess_kurtosis'):.2f} at 183–365 days."),
        "history.u1.coverage": f"{paired:,} common expiry-date strips; {wide} pass the wide-strike rule",
        "history.u1.short_market": f"{numeric(short, 'common_market_excess_kurtosis'):.2f}",
        "history.u1.short_flat": f"{numeric(short, 'common_flat_iv_excess_kurtosis'):.2f}",
        "history.u1.wide": wide,
    })
    smile_dir = RESULTS / "wp5-u1-smile"
    smile_manifest = evidence.json(smile_dir / "smile_manifest.json")
    if smile_manifest["inputs"]["deribit_trades.parquet"] != manifest["inputs"]["deribit_trades.parquet"]:
        raise ValueError("The smile example refers to another historical cache")
    evidence.outputs(smile_dir, smile_manifest, "smile_example_summary.csv", "smile_example.pdf")
    smile, = read_csv(smile_dir / "smile_example_summary.csv", {
        "symbol_chain", "trade_date_utc", "n_trades", "n_distinct_strikes", "market_strip_excess_kurtosis"})
    values.update({
        "history.smile.scope": f"{smile['symbol_chain']}, {smile['trade_date_utc']}, {int(smile['n_distinct_strikes'])} strikes",
        "history.smile.trades": f"{int(smile['n_trades']):,}",
        "us.smile.kurt_example": f"{numeric(smile, 'market_strip_excess_kurtosis'):.2f}",
    })
    u2 = directory / "upgrades/u2"
    manifest = evidence.json(u2 / "manifest.json")
    if (manifest["status"] != "complete" or manifest["conditional_on_target_forward"] is not True
            or manifest["sample_design"] != HISTORICAL_LABEL
            or history["input_sha256"][f"results/{directory.name}/forward_audit/manifest.json"] not in
            (digest for name, digest in manifest["input_sha256"].items()
             if name.endswith(f"/{directory.name}/forward_audit/manifest.json"))):
        raise ValueError("The U2 pricing and hedge results refer to another historical design")
    evidence.outputs(u2, manifest, "oos_pricing.csv", "oos_hedge.csv", "oos_hedge.pdf")
    prices = rows(u2 / "oos_pricing.csv", "model", {"quotes", "wednesdays", "rmse_ticks", "rmse_iv_pp"})
    hedges = rows(u2 / "oos_hedge.csv", "model", {"pairs", "wednesdays", "sd_btc"})
    weeks = read_csv(evidence.record(u2 / "oos_week_coverage.csv", manifest["outputs"]["oos_week_coverage.csv"]), {
        "date", "conditional_price_quotes_compared", "hedge_pairs_compared"})
    forecast_weeks = [row["date"] for row in weeks if int(row["conditional_price_quotes_compared"]) > 0]
    hedge_weeks = [row["date"] for row in weeks if int(row["hedge_pairs_compared"]) > 0]
    winner = min(prices, key=lambda model: numeric(prices[model], "rmse_ticks"))
    hedge_winner = min(prices, key=lambda model: numeric(hedges[model], "sd_btc"))
    price = prices[winner]
    hedge = hedges[hedge_winner]
    values.update({
        "us.u2.best_price_model": winner, "us.u2.best_hedge_model": hedge_winner,
        "history.u2.coverage": (f"{int(price['quotes']):,} forecast quotes across {price['wednesdays']} weeks "
                                f"({min(forecast_weeks)} to {max(forecast_weeks)}); "
                                f"{int(hedge['pairs']):,} hedge pairs across {hedge['wednesdays']} weeks "
                                f"(entries {min(hedge_weeks)} to {max(hedge_weeks)})"),
        "history.u2.period": f"{min(forecast_weeks)} to {max(forecast_weeks)}",
        "history.u2.hedge_gap": f"{1 - min(numeric(hedges[m], 'sd_btc') for m in ('BS', 'SV', 'SVJD')) / max(numeric(hedges[m], 'sd_btc') for m in ('BS', 'SV', 'SVJD')):.0%}",
        "history.u2.hedge_weeks": f"{hedge['wednesdays']}",
        "history.u2.prices": " / ".join(f"{numeric(prices[model], 'rmse_ticks'):.2f}" for model in ("BS", "SV", "SVJD")),
        "history.u2.iv": " / ".join(f"{numeric(prices[model], 'rmse_iv_pp'):.2f}" for model in ("BS", "SV", "SVJD")),
        "history.u2.hedges": " / ".join(f"{numeric(hedges[model], 'sd_btc'):.6f}" for model in ("BS", "SV", "SVJD")),
        "history.u2.unhedged": f"{numeric(hedges['unhedged'], 'sd_btc'):.6f}",
        "history.u2.hedge_cut": floor_percent(1 - max(numeric(hedges[model], "sd_btc") for model in ("BS", "SV", "SVJD"))
                                              / numeric(hedges["unhedged"], "sd_btc")),
    })
    return {"smile": smile_dir / "smile_example.pdf", "maturity": u1 / "maturity_excess_kurtosis.pdf",
            "hedge": u2 / "oos_hedge.pdf"}


def p_text(p):
    """Readable p-value: scientific below 0.001, three decimals otherwise."""
    return f"{p:.1e}".replace("e-0", "e-") if p < 1e-3 else f"{p:.3f}"


def p_relation(p):
    """'< 0.001' below 0.001, otherwise '= 0.xxx'.

    Normal-tail p-values far below 0.001 rest on a bootstrap SE from a few hundred correlated draws, so the slides
    do not print their digits (the same reason the talk discounts Bates's p < 1e-16).
    """
    return "< 0.001" if p < 1e-3 else f"= {p:.3f}"


def floor_percent(share, decimals=1):
    """Percentage rounded down, so that 'at least' stays true after rounding."""
    scale = 10 ** decimals
    return f"{math.floor(float(share) * 100 * scale) / scale:.{decimals}f}%"


def chi2_sf(statistic, df):
    from scipy.stats import chi2
    return float(chi2.sf(float(statistic), df))


def normal_two_sided_p(t):
    return math.erfc(abs(float(t)) / math.sqrt(2))


def half_year_wald(rows, parameter, *, min_wednesdays=20):
    """Diagonal Wald test that a parameter is equal across complete, interior half-year fits.

    Halves use disjoint Wednesdays and week-clustered SEs, so their estimates are treated as independent:
    W = sum w_i (x_i - xbar_w)^2 with w_i = 1/se_i^2 and xbar_w the precision-weighted mean, df = k - 1.
    Halves that are sparse, unsuccessful or at any parameter bound are excluded.
    """
    usable = [row for row in rows if row["status"] == "ok" and not row["at_bounds"].strip()
              and int(row["n_wednesdays"]) >= min_wednesdays]
    if len(usable) < 2:
        return None
    estimates = [float(row[parameter]) for row in usable]
    weights = [1 / float(row[f"{parameter}_se_cluster"]) ** 2 for row in usable]
    mean = sum(w * x for w, x in zip(weights, estimates)) / sum(weights)
    statistic = sum(w * (x - mean) ** 2 for w, x in zip(weights, estimates))
    df = len(usable) - 1
    return {"chi2": statistic, "df": df, "p": chi2_sf(statistic, df), "periods": [row["period"] for row in usable],
            "estimates": estimates}


def retained_by_date(rows):
    return {row["date"][:10]: int(row["n_retained"]) for row in rows if int(row["n_retained"]) > 0}


def panel_overlap(history_rows, control_rows):
    """Wednesdays and trades of the historical panel that also belong to the two-year control panel."""
    history, control = retained_by_date(history_rows), retained_by_date(control_rows)
    shared = sorted(set(history) & set(control))
    return {"history_weeks": len(history), "control_weeks": len(control), "shared_weeks": len(shared),
            "history_trades": sum(history.values()), "shared_trades": sum(history[date] for date in shared),
            "control_only_weeks": len(set(control) - set(history)),
            "first_shared": shared[0], "last_shared": shared[-1]}


U1_BANDS = ((0, 2), (2, 7), (7, 30), (30, 90), (90, 183), (183, 365))


def u1_band_tests(rows):
    """Paired |kurtosis error| differences, SV minus SVJD, per maturity band.

    Positive mean: SVJD is closer to the market. The SE is two-way clustered by trade date and expiry
    (V = V_date + V_expiry - V_date×expiry, no small-sample correction), because strips on one date share a
    variance state and strips of one expiry recur across dates.
    """
    usable = []
    for row in rows:
        if row["status"] != "ok":
            continue
        try:
            market, sv, svjd = (float(row[key]) for key in (
                "market_excess_kurtosis", "sv_strip_excess_kurtosis", "svjd_strip_excess_kurtosis"))
        except ValueError:
            continue
        if all(map(math.isfinite, (market, sv, svjd))):
            usable.append((float(row["maturity_days"]), row["date"], row["expiry"], abs(sv - market) - abs(svjd - market)))
    results = {}
    for low, high in U1_BANDS:
        band = [(date, expiry, d) for days, date, expiry, d in usable if low < days <= high]
        n = len(band)
        if n < 2:
            continue
        mean = sum(d for _, _, d in band) / n

        def clustered(key):
            sums = {}
            for item in band:
                sums[key(item)] = sums.get(key(item), 0.) + item[2] - mean
            return sum(total ** 2 for total in sums.values())

        variance = (clustered(lambda item: item[0]) + clustered(lambda item: item[1])
                    - clustered(lambda item: (item[0], item[1]))) / n ** 2
        results[f"{low}–{high}"] = {"n": n, "mean": mean, "t": mean / math.sqrt(variance),
                                    "expiries": len({expiry for _, expiry, _ in band})}
    return results


def wald_values(evidence, directory, prefix, values):
    """Two-step Wald diagnostics of Table 5 with paired weekly-block bootstrap standard errors."""
    table5 = read_csv(evidence.record(directory / "table5.csv"),
                      {"model", "parameter", "options", "series", "wald_chi2_diagnostic", "p_wald_diagnostic", "bootstrap_successful",
                       "bootstrap_requested"}, allow_empty={"wald_chi2_diagnostic", "p_wald_diagnostic",
                                                          "bootstrap_successful", "bootstrap_requested"})
    sv = {row["parameter"]: row for row in table5 if row["model"] == "SV"}
    for parameter, tag in (("sigma_v", "sigma_v"), ("alpha", "alpha"), ("beta_star_vs_beta", "beta")):
        row = sv[parameter]
        chi2, p = numeric(row, "wald_chi2_diagnostic"), numeric(row, "p_wald_diagnostic")
        if not (chi2 >= 0 and 0 <= p <= 1):
            raise ValueError(f"Invalid Wald diagnostic for {parameter} in {directory}")
        values[f"{prefix}.wald.{tag}.chi2"] = f"{chi2:.1f}"
        values[f"{prefix}.wald.{tag}.options"] = f"{numeric(row, 'options'):.2f}"
        values[f"{prefix}.wald.{tag}.series"] = f"{numeric(row, 'series'):.2f}"
        values[f"{prefix}.wald.{tag}.p"] = p_text(p)
        values[f"{prefix}.wald.{tag}.pr"] = p_relation(p)
        values[f"{prefix}.wald.{tag}.z"] = f"{math.sqrt(chi2):.1f}"
    values[f"{prefix}.wald.draws"] = f"{int(numeric(sv['sigma_v'], 'bootstrap_successful'))}"


def control_r7(evidence, control_dir, values, threshold):
    """Joint SVC likelihood-ratio test (R7) calibrated on the reproduced two-year control panel.

    threshold is the preregistered p cut-off of the Bates SVC conclusion (speech.variant_a.p_max_exclusive).
    """
    values.update({"control.r7.available": "", "control.r7.lr": "", "control.r7.p": "", "control.r7.draws": "",
                   "control.r7.failed": "",
                   "control.r7.sentence": "The joint SVC likelihood-ratio test was not calibrated.",
                   "control.r7.speech": "The joint SVC likelihood-ratio test was not calibrated."})
    out = control_dir / "r7_calibration"
    if not (out / "r7_summary.json").is_file():
        return
    summary = read_checked(evidence.record(out / "r7_summary.json"))
    if summary["status"] != "ok":
        return
    if summary["observed_sha256"] != sha256(evidence.record(out / "observed.json")):
        raise ValueError("The R7 summary does not match its observed fit")
    identity = summary["identity"]
    manifest = json.loads((control_dir / "analysis_manifest.json").read_bytes())
    if (identity["run_id"] != control_dir.name
            or any(manifest["input_sha256"].get(key) != digest for key, digest in identity["cache_sha256"].items())
            or identity["source_sha256"]["r7_calibration.py"] != sha256(ROOT / "src/r7_calibration.py")):
        raise ValueError("The R7 calibration refers to another panel or source")
    p = summary["p_bootstrap"]
    failed = summary["repetitions"] - summary["successful_draws"]
    floor = (1 + failed) / (1 + summary["repetitions"])
    level = "rejects at 5% but not at" if 0.05 > p >= threshold else "rejects at" if p < threshold else "does not reject at"
    floor_text = (f" With {failed} failed draws counted against the null, {1 + failed}/{1 + summary['repetitions']} "
                  f"= {floor:.3f} is the smallest p this run could give." if math.isclose(p, floor) else "")
    values.update({
        "control.r7.available": "yes",
        "control.r7.threshold": f"{threshold:.0%}",
        "control.r7.floor": f"{1 + failed}/{1 + summary['repetitions']}",
        "control.r7.verdict": f"{level} the preregistered {threshold:.0%} criterion",
        "control.r7.repetitions": f"{summary['repetitions']}",
        "control.r7.lr": f"{summary['statistic_r7']:.1f}",
        "control.r7.p": f"{p:.3f}",
        "control.r7.draws": f"{summary['exceedances']} of {summary['successful_draws']}",
        "control.r7.failed": f"{summary['repetitions'] - summary['successful_draws']}",
        "control.r7.sentence": (
            f"On the reproduced two-year control, Bates's joint SVC restriction gives LR {summary['statistic_r7']:.1f}; "
            f"{summary['exceedances']} of {summary['successful_draws']} converged draws simulated under SVC reach it, and "
            f"the {summary['repetitions'] - summary['successful_draws']} non-converged draws count against the null, "
            f"so bootstrap p = {p:.3f}. That {level} our preregistered {threshold:.0%} criterion for the joint test."
            f"{floor_text}"),
        "control.r7.speech": (
            f"On the two-year control, Bates's joint restriction test gives LR {summary['statistic_r7']:.1f} and bootstrap "
            f"p = {p:.3f}: that {level} our preregistered {threshold:.0%} criterion"
            + (f", and {p:.3f} is the smallest p possible with {failed} failed draws." if floor_text else ".")),
    })


SPEC_LABELS = {"btc_primary_window": "BTC 14–17 UTC (control refit)", "btc_robustness_window": "BTC 08–11 UTC",
               "eth_primary_window": "ETH 14–17 UTC", "eth_robustness_window": "ETH 08–11 UTC"}


def spec_table(evidence, control_dir, values, specs=None):
    """R3–R6 point estimates for the registered window and currency robustness specifications."""
    out = control_dir / "spec_points"
    manifest = evidence.json(out / "manifest.json")
    if manifest["analysis_run_id"] != control_dir.name:
        raise ValueError("The robustness specifications refer to another analysis")
    evidence.outputs(out, manifest, "r3_r6.csv", "model_fits.csv", key="output_sha256")
    metrics = read_csv(out / "r3_r6.csv", {"spec", "trades", "wednesdays", "id", "metric", "status", "value"})
    fits = read_csv(out / "model_fits.csv", {"spec", "model", "status"})
    if any(row["status"] != "ok" for row in fits):
        raise ValueError("A robustness-specification fit did not converge")
    by = {}
    for row in metrics:
        by.setdefault(row["spec"], {"trades": int(row["trades"]), "wednesdays": int(row["wednesdays"])})[row["metric"]] = row["value"]
    rows, ratios = [], {}
    for spec, label in SPEC_LABELS.items():
        case = by[spec]
        if specs is not None:
            specs.add(specification("control", currency=spec.split("_")[0].upper(), window=spec.split("_")[1]))
        ratios[spec] = float(case["sigma_v_ratio"])
        rows.append((label, f"{case['trades']:,}", case["ascending_pseudo_loglikelihood_order"],
                     f"{float(case['option_sigma_v']):.2f} / {float(case['series_sigma_v']):.2f}", f"{ratios[spec]:.2f}",
                     f"{float(case['option_half_life_months']):.1f} / {float(case['series_half_life_months']):.1f}"))
    published = values["history.control.ratio"]
    if abs(ratios["btc_primary_window"] - float(published)) > 0.01:
        raise ValueError("The refitted control does not reproduce the published option-to-series ratio")
    others = [ratios[spec] for spec in ("btc_robustness_window", "eth_primary_window", "eth_robustness_window")]
    values.update({
        "spec.ratio.min": f"{min(others):.2f}", "spec.ratio.max": f"{max(others):.2f}",
        "spec.btc08.ratio": f"{ratios['btc_robustness_window']:.2f}", "spec.eth14.ratio": f"{ratios['eth_primary_window']:.2f}",
        "spec.eth08.ratio": f"{ratios['eth_robustness_window']:.2f}",
        "spec.same_order": "yes" if len({by[spec]["ascending_pseudo_loglikelihood_order"] for spec in SPEC_LABELS}) == 1 else "no",
        "spec.sentence": (
            f"On the two-year calendar the 08–11 UTC window and ETH keep the BTC column's order (DVJD above SV), "
            f"ratios {min(others):.2f}–{max(others):.2f} (B6b)."
            if len({by[spec]["ascending_pseudo_loglikelihood_order"] for spec in SPEC_LABELS}) == 1 else
            f"On the two-year calendar the 08–11 UTC window and ETH change the model order; ratios "
            f"{min(others):.2f}–{max(others):.2f} (B6b)."),
        "spec.series_half_life.min": f"{min(float(by[spec]['series_half_life_months']) for spec in SPEC_LABELS):.1f}",
        "spec.series_half_life.max": f"{max(float(by[spec]['series_half_life_months']) for spec in SPEC_LABELS):.1f}",
    })
    lines = [r"\begin{tabularx}{\linewidth}{@{}lrXrrr@{}}", r"\toprule",
             r"Specification & Trades & Model order & $\sigma_v$ options / series & Ratio & Half-lives \\", r"\midrule"]
    lines += [" & ".join(format_latex(cell) for cell in row) + r" \\" for row in rows]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabularx}", ""])


U3_LABELS = {"ols": "NL-OLS (main)", "gls": "NL-GLS, Bates eqs. 23–26", "iv_weighted": "IV-weighted NL-OLS"}


def estimator_table(evidence, control_dir, values, specs=None):
    """U3: SV consistency and SVJD jump decomposition under the three registered estimators."""
    out = control_dir / "estimator_comparison"
    manifest = evidence.json(out / "manifest.json")
    if manifest.get("complete") is not True or manifest["identity"]["run_id"] != control_dir.name:
        raise ValueError("The estimator comparison is incomplete or refers to another panel")
    evidence.outputs(out, manifest, "estimator_comparison.csv")
    rows = {(row["estimator"], row["model"]): row for row in read_csv(out / "estimator_comparison.csv", {
        "estimator", "model", "status", "at_bounds", "lnL", "sigma_v_ratio_options_over_series", "lam", "delta",
        "jump_share"}, allow_empty={"at_bounds", "lam", "delta", "jump_share", "sigma_v_ratio_options_over_series"})}
    if any(row["status"] != "ok" for row in rows.values()):
        raise ValueError("An estimator-comparison fit did not converge")
    table_rows = []
    for estimator, label in U3_LABELS.items():
        sv, svjd = rows[estimator, "SV"], rows[estimator, "SVJD"]
        if specs is not None:
            specs.add(specification("control", estimator=estimator))
        bound = f" ({svjd['at_bounds'].replace('sigma_v', 'σv').replace('_', ' ')} at bound)" if svjd["at_bounds"] else ""
        table_rows.append((label, f"{numeric(sv, 'sigma_v_ratio_options_over_series'):.2f}",
                           f"{numeric(svjd, 'lam'):.1f}{bound}"))
        values[f"u3.{estimator}.ratio"] = f"{numeric(sv, 'sigma_v_ratio_options_over_series'):.2f}"
        values[f"u3.{estimator}.lam"] = f"{numeric(svjd, 'lam'):.1f}"
    interior = [numeric(rows[e, "SVJD"], "lam") for e in U3_LABELS if not rows[e, "SVJD"]["at_bounds"]]
    bounded = [(e, rows[e, "SVJD"]) for e in U3_LABELS if rows[e, "SVJD"]["at_bounds"]]
    ratios = [numeric(rows[e, "SV"], "sigma_v_ratio_options_over_series") for e in U3_LABELS]
    if len(interior) < 2:
        raise ValueError("Fewer than two interior SVJD estimator fits")
    bound_note = "; ".join(f"{U3_LABELS[e].split(' (')[0]} reaches {numeric(row, 'lam'):.0f} with "
                           f"{row['at_bounds'].replace('sigma_v', 'σv').replace('_', ' ')} at its bound" for e, row in bounded)
    values.update({"u3.lam.min": f"{min(interior):.1f}", "u3.lam.max": f"{max(interior):.1f}",
                   "u3.lam.bound_note": bound_note,
                   "u3.lam.bound_short": " and ".join(f"{numeric(row, 'lam'):.0f}" for _, row in bounded),
                   "u3.ratio.min": f"{min(ratios):.2f}", "u3.ratio.max": f"{max(ratios):.2f}"})
    lines = [r"\begin{tabularx}{\linewidth}{@{}Xrr@{}}", r"\toprule",
             r"Estimator & SV: $\sigma_v$ ratio, options / series & SVJD: $\lambda^*$ per year \\", r"\midrule"]
    lines += [" & ".join(format_latex(cell) for cell in row) + r" \\" for row in table_rows]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabularx}", ""])


R7_FORWARDS = {"primary_index_times_basis": "Index × basis", "nearest_futures_trade_5min": "Nearest futures",
               "crossfit_iv_implied": "Cross-fitted IV", "call_put_parity": "Call–put parity"}


def r7_forward_table(evidence, control_dir, values, specs=None):
    """Joint SVC test (R7) on the two-year control for each registered forward and support."""
    cases = control_dir / "r7_calibration_cases"
    rows, null_max, calibrated, uncalibrated, repetitions = [], 0., [], [], set()
    for method, label in R7_FORWARDS.items():
        for support in ("method_specific", "common"):
            if method == "primary_index_times_basis" and support == "method_specific":
                case = control_dir / "r7_calibration"
                trades, weeks = values["control.n_trades"], values["control.n_wednesdays"]
            else:
                case = cases / f"{method}__{support}"
                if not (case / "observed.json").is_file():
                    continue
                info = evidence.json(case / "case.json")
                if info["method"] != method or info["support"] != support:
                    raise ValueError(f"{case} has another forward or support")
                trades, weeks = f"{info['n_trades']:,}", f"{info['n_wednesdays']}"
            observed = read_checked(evidence.record(case / "observed.json"))
            if observed["identity"]["run_id"] != control_dir.name:
                raise ValueError(f"{case} refers to another analysis")
            summary_path = case / "r7_summary.json"
            draws = [read_checked(path) for path in sorted((case / "draws").glob("*.json"))]
            failed = sum(draw["lr"] is None for draw in draws)
            converged = [draw["lr"] for draw in draws if draw["lr"] is not None]
            if summary_path.is_file():
                summary = read_checked(evidence.record(summary_path))
                if summary["observed_sha256"] != sha256(case / "observed.json"):
                    raise ValueError(f"{summary_path} does not match its observed fit")
                repetitions.add(summary["repetitions"])
                missing = summary["repetitions"] - summary["successful_draws"]
                if len(converged) != summary["successful_draws"]:
                    raise ValueError(f"{summary_path} disagrees with its draw files")
                null_max = max([null_max, *converged])
                calibrated.append(summary["successful_draws"])
                if summary["status"] == "ok":
                    status = (f"p = {summary['p_bootstrap']:.3f}; {summary['exceedances']} of "
                              f"{summary['successful_draws']} reach it, {missing} failed")
                else:
                    status = (f"p undefined: {missing} of {summary['repetitions']} null fits failed; "
                              f"{summary['exceedances']} of {summary['successful_draws']} reach it")
            elif draws:
                status = f"not calibrated: {failed} of the first {len(draws)} null fits failed"
                uncalibrated.append(len(converged))
            else:
                status = "not calibrated (small panel)"
                uncalibrated.append(0)
            if specs is not None:
                specs.add(specification("control", forward=method, support=support))
            rows.append((label, "own" if support == "method_specific" else "common", f"{trades} / {weeks}",
                         f"{observed['statistic_r7']:.1f}", status))
    (draws_planned,) = repetitions
    lines = [r"\begin{tabularx}{\linewidth}{@{}llrrX@{}}", r"\toprule",
             rf"Forward & Support & Trades / weeks & LR & Bootstrap under SVC ({draws_planned} draws) \\", r"\midrule"]
    lines += [" & ".join(format_latex(cell) for cell in row) + r" \\" for row in rows]
    values["r7fwd.null.max"] = f"{null_max:.1f}"
    values["r7fwd.null.panels"] = f"{len(calibrated)}"
    values["r7fwd.null.draws"] = ", ".join(map(str, calibrated[:-1])) + f" and {calibrated[-1]}"
    values["r7fwd.small.panels"] = f"{len(uncalibrated)}"
    values["r7fwd.small.draws"] = f"{min(uncalibrated)}–{max(uncalibrated)}"
    values["r7fwd.lr.min"] = f"{min(float(row[3]) for row in rows):.1f}"
    values["r7fwd.lr.max"] = f"{max(float(row[3]) for row in rows):.1f}"
    return "\n".join([*lines, r"\bottomrule", r"\end{tabularx}", ""])


def control_r9(evidence, control_dir, values):
    """R9: jumps given the time-series restriction (SVC null, SVJDC alternative) on the two-year control."""
    values.update({"control.r9.available": "", "control.r9.lr": "", "control.r9.p": "",
                   "control.r9.sentence": "The joint jump test given the restriction (R9) was not calibrated.",
                   "control.r9.speech": "The joint jump test given the restriction (R9) was not calibrated."})
    out = control_dir / "r9_calibration"
    if not (out / "r9_summary.json").is_file():
        return
    summary = read_checked(evidence.record(out / "r9_summary.json"))
    if (summary["status"] != "ok" or summary["completed_draws"] != summary["repetitions"]
            or summary["observed_null_sha256"] != sha256(evidence.record(out / "observed_null.json"))
            or summary["observed_jump_sha256"] != sha256(evidence.record(out / "observed_jump.json"))
            or summary["identity"]["run_id"] != control_dir.name):
        raise ValueError("The R9 summary is incomplete or refers to other observed fits")
    r9, r7 = summary["r9"], summary["r7_byproduct"]
    failed = summary["repetitions"] - r9["successful_draws"]
    paper = load_yaml(ROOT / "src/paper_numbers.yaml")["table5"]["lr_tests_p94"]["jumps_SVC_vs_SVJDC"]
    values.update({
        "control.r9.available": "yes", "control.r9.lr": f"{r9['statistic']:,.0f}", "control.r9.p": f"{r9['p_bootstrap']:.3f}",
        "control.r9.r7_p": f"{r7['p_bootstrap']:.3f}", "paper.r9.p": paper.replace("p ", "").strip(),
        "control.r9.sentence": (
            f"Given that restriction, jumps are still needed: the SVJDC-versus-SVC LR is {r9['statistic']:,.0f}, "
            f"{r9['exceedances']} of {r9['successful_draws']} converged null draws reach it and {failed} failed draws count "
            f"against the null, so bootstrap p = {r9['p_bootstrap']:.3f}."),
        "control.r9.speech": (f"Given that restriction, jumps are still needed: LR {r9['statistic']:,.0f}, bootstrap "
                              f"p = {r9['p_bootstrap']:.3f}."),
    })


def extra_values(evidence, directory, control_dir, values):
    """Results computed by earlier stages that the slides need beyond the core tables."""
    wald_values(evidence, directory, "history", values)
    wald_values(evidence, control_dir, "control", values)
    if values["us.lr.svc.p"] == "pending":
        values["us.answer_sentence"] = (
            f"Options need {values['us.sv.ratio']} times the volatility of variance seen in their own weekly series "
            f"(Wald z = {values['history.wald.sigma_v.z']}, p {values['history.wald.sigma_v.pr']}), as Bates found for the mark.")

    control_r7(evidence, control_dir, values, float(load_yaml(COMPARISON)["speech"]["variant_a"]["p_max_exclusive"]))
    control_r9(evidence, control_dir, values)

    # BTC analogue of Table 6: no jumps in weekly futures returns given the option-implied SVJD variance.
    t6 = RESULTS / "cpu-btc-table6-stock-20261204"
    completion = evidence.json(t6 / "table6_stock_completion.json")
    observed = evidence.json(t6 / "table6_observed_manifest.json")
    evidence.outputs(t6, completion, "table6_bootstrap_lrs_incomplete.csv", key="output_sha256")
    design = observed["design"]["input_sha256"]
    if (design["option_params_svjd.yaml"] != sha256(directory / "option_params_svjd.yaml")
            or design["variance_svjd.csv"] != sha256(directory / "variance_svjd.csv")
            or design["config_historical.yaml"] != sha256(DESIGN)):
        raise ValueError("The BTC Table 6 run refers to another historical fit")
    draws = read_csv(t6 / "table6_bootstrap_lrs_incomplete.csv", {"replicate", "no_jumps_free_marks"})
    registered = int(completion["registered_draws"])
    lr = float(observed["r12"]["observed_lr"])
    valid = [float(row["no_jumps_free_marks"]) for row in draws if math.isfinite(float(row["no_jumps_free_marks"]))]
    failures = registered - len(valid)
    if failures != completion["failed_draws"] or len(valid) != completion["successful_draws"]:
        raise ValueError("The BTC Table 6 draws differ from their completion record")
    larger = sum(value >= lr - 1e-9 for value in valid)
    p = (1 + larger + failures) / (1 + registered)
    paper = load_yaml(ROOT / "src/paper_numbers.yaml")
    r13 = observed["r13"]
    if r13["status"] != "reference_available":
        raise ValueError("The BTC R13 (cv1 = 0) test has no reference distribution")
    values.update({
        "history.t6.weeks": f"{observed['design']['n_weeks']}",
        "history.t6.period": f"{observed['design']['first_origin'][:10]} to {observed['design']['last_endpoint'][:10]}",
        "history.t6.lr": f"{lr:.2f}",
        "history.t6.p": f"{p:.2f}",
        "history.t6.draws": f"{len(valid)}/{registered}",
        "history.t6.failed": f"{failures}",
        "history.t6.cv1": f"{float(r13['unrestricted_cv1']):g}",
        "history.t6.r13.lr": f"{float(r13['observed_lr']):.2f}",
        "history.t6.r13.p": f"{float(r13['reference_p']):.2f}",
        "paper.t6.p_no_jumps": f"{paper['table6']['no_jumps_p']['SVJDC']:.3f}",
        "paper.t6.p_no_jumps_svjd": f"{paper['table6']['no_jumps_p']['SVJD']:.3f}",
        "paper.t6.p_no_info": f"{paper['table6']['A_unconstrained']['SVJD']['p_no_info']:.3f}",
        "paper.t6.cv1": f"{paper['table6']['A_unconstrained']['SVJD']['cv1']:.2f}",
        "paper.t6.n": f"{paper['table7']['bates_1984_1991_futures']['n']}",
    })

    # U6: variance risk premium on the two-year calendar.
    vrp = json.loads(evidence.record(RESULTS / "vrp/vrp_summary.json").read_bytes())
    evidence.record(RESULTS / "vrp/vrp_weeks.csv")
    for name, digest in vrp["inputs"].items():
        path = ROOT / "data/cache" / name if name.endswith(".parquet") else ROOT / name
        if path.exists() and sha256(path) != digest:
            raise ValueError(f"The VRP summary was computed from another {name}")
    if vrp["inputs"]["deribit_trades.parquet"] != json.loads((control_dir / "analysis_manifest.json").read_bytes())[
            "input_sha256"]["data/cache/deribit_trades.parquet"]:
        raise ValueError("The VRP summary does not use the two-year control cache")
    values.update({
        "u6.p": f"{normal_two_sided_p(vrp['t_stat']):.2f}",
        "u6.weeks": f"{vrp['weeks']}", "u6.period": f"{vrp['first']} to {vrp['last']}",
        "u6.implied_vol": f"{vrp['mean_implied_vol']:.1%}", "u6.realized_vol": f"{vrp['realized_vol']:.1%}",
        "u6.premium": f"{vrp['mean_premium_variance']:.3f}", "u6.t": f"{vrp['t_stat']:.2f}",
        "u6.lags": f"{vrp['newey_west_lags']}", "u6.positive": f"{vrp['share_weeks_positive']:.0%}",
    })

    # U5: the mark with spot data, and currency implied variance (EVZ).
    series = RESULTS / "timeseries"
    t7 = {(row["series"], row["sample"]): row for row in read_csv(evidence.record(series / "table7.csv"), {
        "series", "sample", "n", "lr", "p_bootstrap", "p_chi_bar", "excluded_date_end"},
        allow_empty={"lr", "p_bootstrap", "p_chi_bar", "excluded_date_end"})}
    spot, spot_ex = t7["USD_per_DM_spot_1984_1991", "all"], t7["USD_per_DM_spot_1984_1991", "without_largest_week"]
    modern, modern_ex = t7["USD_per_DM_equivalent", "all"], t7["USD_per_DM_equivalent", "without_largest_week"]
    cir = {row["series"]: row for row in read_csv(evidence.record(series / "cir_external.csv"), {
        "series", "n", "date_start", "date_end", "sigma_v", "half_life_months"})}["EVZ"]
    values.update({
        "u5.spot.n": spot["n"], "u5.spot.lr": f"{numeric(spot, 'lr'):.2f}",
        "u5.spot.p_boot": f"{numeric(spot, 'p_bootstrap'):.3f}", "u5.spot.p_chi": f"{numeric(spot, 'p_chi_bar'):.3f}",
        "u5.spot.ex_date": spot_ex["excluded_date_end"], "u5.spot.ex_lr": f"{numeric(spot_ex, 'lr'):.2f}",
        "u5.spot.ex_p": f"{numeric(spot_ex, 'p_bootstrap'):.2f}",
        "u5.modern.n": modern["n"], "u5.modern.lr": f"{numeric(modern, 'lr'):.1f}",
        "u5.modern.p_boot": f"{numeric(modern, 'p_bootstrap'):.3f}",
        "u5.modern.p_chi": p_relation(numeric(modern, "p_chi_bar")).removeprefix("= "),
        "u5.modern.ex_date": modern_ex["excluded_date_end"], "u5.modern.ex_lr": f"{numeric(modern_ex, 'lr'):.2f}",
        "u5.modern.ex_p": f"{numeric(modern_ex, 'p_bootstrap'):.3f}",
        "u5.modern.period": "{}–{}".format(*(read_csv(evidence.record(series / "weekly_USD_per_DM_equivalent.csv"),
                                                    {"date_end"})[index]["date_end"][:4] for index in (0, -1))),
        "u5.evz.n": cir["n"], "u5.evz.period": f"{cir['date_start'][:4]}–{cir['date_end'][:4]}",
        "u5.evz.sigma_v": f"{numeric(cir, 'sigma_v'):.3f}", "u5.evz.half_life": f"{numeric(cir, 'half_life_months'):.2f}",
    })


TABLE2_COLUMNS = (("alpha", r"$\alpha$", 3), ("beta_star", r"$\beta^*$", 2), ("sigma_v", r"$\sigma_v$", 3),
                  ("rho", r"$\rho$", 3), ("lam", r"$\lambda^*$", 2), ("kbar", r"$\bar k^*$", 3), ("delta", r"$\delta$", 3))
DERIVED_COLUMNS = (("half_life_months", "Half-life, months", 1),)
# Jump-size parameters withheld for BTC under the jump-interpretation rule (config.yaml reporting
# publish_jump_size_requires); λ* is shown, as on B7.
TABLE2_WITHHELD = ("kbar", "delta")


def table2_backup(fits_path, paper_table2, values, withheld=TABLE2_WITHHELD):
    """Bates Table 2 next to the historical BTC fit; parameters at a bound get no SE and no derived quantities,
    and BTC jump-size parameters are not reported."""
    btc = rows(fits_path, "model", {"model", "status", "at_bounds", "lnL"}, allow_empty={"at_bounds"})

    def cell(text, se=""):
        return rf"\begin{{tabular}}[t]{{@{{}}r@{{}}}}{text}\\[-2pt]{{\tiny {se}}}\end{{tabular}}" if se else text

    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll" + "r" * (len(TABLE2_COLUMNS) + 2) + "@{}}",
             r"\toprule",
             " & ".join(["Model", "", *(label for _, label, _ in TABLE2_COLUMNS), "Half-life", "lnL"]) + r" \\",
             r"\midrule"]
    flagged = []
    for model in ("BS", "DV", "DVJD", "SV", "SVJD"):
        paper, ours = paper_table2.get(model, {}), btc[model]
        bounds = {name.strip() for name in ours["at_bounds"].split(",") if name.strip()}
        bounds = {"beta_star" if name == "beta" else name for name in bounds}
        paper_cells, our_cells = [], []
        for key, _, digits in TABLE2_COLUMNS:
            value = paper.get(key)
            paper_cells.append(cell(f"{value:.{digits}f}", f"({paper[key + '_se']:.{max(digits, 3)}f})")
                               if value is not None and f"{key}_se" in paper else
                               f"{value:.{digits}f}" if value is not None else "")
            if not ours.get(key, "").strip():
                our_cells.append("")
            elif key in withheld:
                our_cells.append("n.r.")
            elif key in bounds:
                our_cells.append(cell(f"{float(ours[key]):g}", "at bound"))
                flagged.append((model, key, float(ours[key])))
            else:
                our_cells.append(cell(f"{float(ours[key]):.{digits}f}", f"({float(ours[key + '_se_cluster']):.{max(digits, 3)}f})"))
        paper_hl = paper.get("half_life_months")
        our_hl = ours.get("half_life_months", "").strip()
        paper_cells.append(f"{paper_hl:.1f}" if paper_hl is not None else "")
        our_cells.append("n/a" if our_hl and bounds & {"beta_star"} else f"{float(our_hl):.1f}" if our_hl else "")
        paper_cells.append(f"{paper['lnL']:,.0f}")
        our_cells.append(f"{float(ours['lnL']):,.0f}")
        lines.append(" & ".join([model, "Bates", *paper_cells]) + r" \\")
        lines.append(" & ".join(["", "BTC", *our_cells]) + r" \\[2pt]")
    names = {"beta_star": "β*", "sigma_v": "σv", "lam": "λ*"}
    values["table2.bounds"] = "; ".join(f"{model} {names.get(key, key)} = {value:g} at its bound"
                                        for model, key, value in flagged) or "no parameter at a bound"
    values["table2.svjd_beta"] = next((f"{value:g}" for model, key, value in flagged
                                       if model == "SVJD" and key == "beta_star"), "")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular*}", ""])


def count_ci(events, n, low, high):
    return f"{events}/{n}, 95% CI {float(low):.1%}–{float(high):.1%}"


def simulation_table_values(evidence, recovery_dir, identification, values):
    """Known-truth diagnostics for B4: every world, the failed free-SVJD checks and the SVJDC recovery."""
    sims = RESULTS / "btc_20261204/simulations"
    summary = {row["world"]: row for row in read_csv(evidence.record(sims / "panel_summary.csv"), {"world", "repetitions"})}
    checks = {(row["world"], row["check"]): row for row in read_csv(evidence.record(sims / "panel_checks.csv"), {
        "world", "check", "passed", "repetitions", "valid_repetitions", "value", "rule"})}
    recovery = {(row["world"], row["metric"]): row for row in read_csv(recovery_dir / "summary.csv", {
        "world", "metric", "n", "events", "rate", "ci_low", "ci_high"}, allow_empty={"ci_low", "ci_high"})}
    cir = {(row["n"], row["parameter"]): row for row in read_csv(evidence.record(sims / "cir_summary.csv"), {
        "n", "parameter", "truth", "mean"})}

    def event(world, metric):
        row = summary[world]
        return count_ci(int(numeric(row, f"{metric}_events")), int(numeric(row, f"{metric}_tested")),
                        row[f"{metric}_lo_95"], row[f"{metric}_hi_95"])

    def failed_free(world):
        check = checks[world, "sqrt_jump_variance"]
        verdict = "fail" if check["passed"] == "False" else "pass"
        events = round(float(check["value"]) * int(check["valid_repetitions"]))
        limit = re.search(r"at most (\d+%)", check["rule"])
        return f"{events}/{check['valid_repetitions']} (limit {limit[1] + ': ' if limit else ''}{verdict})"

    lam, delta, share = (recovery["J", metric] for metric in ("lambda_within_2se", "delta_within_2se",
                                                               "jump_share_within_2se"))
    values.update({
        "sims.panels": summary["J"]["repetitions"], "sims.days": summary["J"]["n_days"],
        "sims.J.reject_svc": event("J", "svc_empirical_p"),
        "sims.SV.size": event("SV", "svc_empirical_p"),
        "sims.SV.false_jump": event("SV", "jump_empirical_p"),
        "sims.BS.smile": event("BS", "smile_iv_svjd"),
        "sims.BS.free_jump": failed_free("BS"), "sims.SV.free_jump": failed_free("SV"),
        "sims.cutoff": f"{values['us.sims.SV.constrained_cutoff']}",
        "sims.svjdc.panels": lam["n"],
        "sims.svjdc.lam": f"{lam['events']}/{lam['n']}", "sims.svjdc.delta": f"{delta['events']}/{delta['n']}",
        "sims.svjdc.share": f"{share['events']}/{share['n']}",
        "sims.svjdc.lam_median": f"{float(lam['median']):.3f}", "sims.svjdc.lam_truth": f"{float(lam['truth']):.2f}",
        "cir.beta.104.mean": f"{float(cir[values['control.n_wednesdays'], 'beta']['mean']):.2f}",
        "cir.beta.104.truth": f"{float(cir[values['control.n_wednesdays'], 'beta']['truth']):.1f}",
    })
    size = recovery["SV", "sv_vs_svjd_reject"]
    failures = int(identification["size"]["sv_vs_svjd"]["requested"]) - int(size["n"])
    values["us.sims.SV.lr_count"] = f"{size['events']}/{size['n']} valid, {failures} failed"
    values["us.sims.SV.lr_ci"] = (f"{float(size['ci_low']):.1%}–{float(size['ci_high']):.1%} "
                                  f"({float(size['ci_low_allow_missing']):.1%}–"
                                  f"{float(size['ci_high_allow_missing']):.1%} with failures)")


def readme_comparison(values, control, paper_ranking, paper_ratio, ratio, control_ratio, status, run_id):
    """Markdown 'paper versus us' block for README, from the same values as the slides."""
    def row(*cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    jump = {"pending": "pending", "calibrated": f"p = {status.get('btc_jump_p')}",
            "conditional_upper_bound": f"conditional p ≤ {status.get('btc_jump_p_upper')}"}[status["btc_jump"]]
    lines = [
        row("Measure", "Bates, Deutsche mark", "BTC, available history", "BTC, original two-year control"),
        "|---|---|---|---|",
        row("Wednesdays with fitted prices", values["paper.wednesdays"], values["us.n_wednesdays"], control["us.n_wednesdays"]),
        row("Wednesdays shared with the historical panel", "—", "—",
            f"all {values['overlap.weeks']} ({values['overlap.trades']} of {values['overlap.history_trades']} "
            f"historical trades, {values['overlap.share']})"),
        row("Option trades", values["paper.trades"], values["us.n_trades"], control["us.n_trades"]),
        row("In-sample model order", paper_ranking, values["us.lnL.ranking_text"], control["us.lnL.ranking_text"]),
        row("Volatility of variance, options / series", f"{values['paper.sv.options']} / {values['paper.sv.series']}",
            f"{values['us.sv.sigma_v_options']} / {values['us.sv.sigma_v_series']}",
            f"{control['us.sv.sigma_v_options']} / {control['us.sv.sigma_v_series']}"),
        row("Option-to-series ratio", f"{paper_ratio:.2f}", f"{ratio:.2f}", f"{control_ratio:.2f}"),
        row("SV half-lives, months, options / series", values["history.paper.halflives"].replace(" and ", " / "),
            values["history.sv.halflives"].replace(" and ", " / "), values["control.sv.halflives"].replace(" and ", " / ")),
        row("Equal volatility of variance", f"joint LR, p {values['paper.svc.p']}",
            f"two-step Wald χ² {values['history.wald.sigma_v.chi2']} (z = {values['history.wald.sigma_v.z']}), "
            f"p {values['history.wald.sigma_v.pr']}",
            f"two-step Wald χ² {values['control.wald.sigma_v.chi2']} (z = {values['control.wald.sigma_v.z']}), "
            f"p {values['control.wald.sigma_v.pr']}"),
        row("Joint SVC restriction (R7)", f"p {values['paper.svc.p']}", "not calibrated",
            f"LR {values['control.r7.lr']}, bootstrap p = {values['control.r7.p']} (floor {values['control.r7.floor']}; "
            f"{values['control.r7.verdict']})" if values["control.r7.available"] else "not calibrated"),
        row("Jumps given the restriction (R9)", f"p {values['paper.r9.p']}", "not calibrated",
            f"LR {values['control.r9.lr']}, bootstrap p = {values['control.r9.p']}" if values["control.r9.available"]
            else "not calibrated"),
        row("Zero jump intensity in options", "rejected (joint test)", f"bootstrap under fitted SV, {jump}", "not run"),
        row("No jumps in weekly futures returns", f"p = {values['paper.t6.p_no_jumps_svjd']} (SVJD variance), "
            f"{values['paper.t6.p_no_jumps']} (SVJDC)",
            f"LR {values['history.t6.lr']}, p ≤ {values['history.t6.p']} ({values['history.t6.weeks']} weeks, "
            f"{values['history.t6.period']})", "not run"),
        row("Option variance informative in weekly returns (cv1 = 0)",
            f"cv1 = {values['paper.t6.cv1']}, p = {values['paper.t6.p_no_info']}",
            f"fitted cv1 = {values['history.t6.cv1']}: LR {values['history.t6.r13.lr']}, p = {values['history.t6.r13.p']}; "
            f"the weekly test is effectively constant-variance", "not run"),
        row("SVJD residual SD", values["paper.residual_ticks"] + " (NL-GLS)", values["history.residual_sd"], "—"),
        row("Half-year parameter stability", f"rejected, p {load_yaml(ROOT / 'src/paper_numbers.yaml')['table4']['stability_test_p'].split(' (')[0]}",
            f"registered test incomplete; {values['history.stab.k']} complete halves {values['history.stab.periods']}: "
            f"σv {values['history.stab.sigma_v']}, β* {values['history.stab.beta']}", "shares those halves"),
        row("Excess kurtosis of weekly returns, all / without largest week",
            f"{values['paper.t7.kurt_all']} / {values['paper.t7.kurt_ex']}", f"{values['us.t7.kurt_all']} / {values['us.t7.kurt_ex']}", "—"),
        row("Table 1 Fourier prices", "published", f"{values['history.table1.n']}/25 within {values['us.table1.maxdiff']} cents", "same code"),
    ]
    notes = [
        "Why the numbers differ: BTC options are European and coin-settled, while Bates used American PHLX options on the mark; "
        "bitcoin variance is far higher, and its persistence is imprecisely estimated and depends on the sample "
        f"(SV half-lives {values['history.sv.halflives']} months historically, {values['control.sv.halflives']} on the "
        "two-year control); we fit by concentrated NL-OLS where Bates used NL-GLS; "
        "the main fit uses quarterly expiries, while the maturity study (U1) uses every listed expiry instead of two bins; "
        "and forwards come from the index and dated futures within the same Wednesday window. The qualitative result reproduces: options need a far more volatile variance than "
        f"their own weekly series shows. Neither weekly futures series rejects no jumps (DM p = {values['paper.t6.p_no_jumps']}, "
        f"BTC p ≤ {values['history.t6.p']}). A simulation of the fixed-mark, known-variance test at Bates's DM parameters "
        f"gives {values['history.power.104']} power at 104 weeks and {values['history.power.385']} at "
        f"{values['paper.t6.n']}, Bates's sample length, an upper bound; power at BTC variance and jump scale was not "
        "simulated. The two-year control shares all its Wednesdays with the historical panel, so it is a sensitivity "
        "check, not independent confirmation.",
        "",
        "Main deviations (details and dates in DEVIATIONS.md):",
        "",
        "- The historical panel reports the two-step Wald test of equal volatility of variance; the joint R7 and R9 "
        "tests are calibrated only on the two-year control.",
        "- Estimation is concentrated NL-OLS (NL-GLS and IV weights are robustness fits on the control, slide B7).",
        "- The forward is the Deribit index times the median futures basis; three alternative forwards are reported (B6, B6c).",
        "- BTC jump size is not reported, because the constrained model fails the known-truth size check.",
        "- The BTC jump-presence bound and the R7 calibration were completed after the compute servers were released; "
        "the jump bound is conditional on the unrun stock reducer.",
        "- Post-hoc additions after the data: the half-year Wald on complete halves, the U1 band t-statistics, the panel "
        "overlap count and the U2 date ranges.",
        f"- Specifications fitted with the option models: {values['spec.count']} distinct panel designs (calendar, "
        f"currency, window, forward, support and estimator), {values['spec.count.history']} on the historical calendar "
        f"and {values['spec.count.control']} on the two-year control; they are listed under Specifications below.",
        "",
        f"{values['us.jump.size_sentence']} "
        f"{values['control.r7.sentence']} {values['control.r9.sentence']} See DEVIATIONS.md. "
        f"[Original server comparison, Russian, 4 December (R7, R9 and R12–R14 were completed later and appear above)]"
        f"(results/{run_id}/paper_vs_us.md) · [Defense slides](results/{run_id}/defense/Paper8_Defense.pdf) "
        f"· [Speaker notes](results/{run_id}/defense/SPEECH_EN.md) · [Q&A](results/{run_id}/defense/QA_EN.md)",
    ]
    return "\n".join([*lines, "", *notes])


def update_readme(block):
    from src.build_docs import COMPARISON_BEGIN, COMPARISON_END
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if text.count(COMPARISON_BEGIN) != 1 or text.count(COMPARISON_END) != 1:
        raise ValueError("README.md must contain one generated comparison block")
    prefix, _, rest = text.partition(COMPARISON_BEGIN)
    _, _, suffix = rest.partition(COMPARISON_END)
    readme.write_text(prefix + COMPARISON_BEGIN + "\n\n" + block + "\n\n" + COMPARISON_END + suffix, encoding="utf-8")


def publish_canonical_speech(speech, destination):
    with TemporaryDirectory(prefix=".history-speech-", dir=destination.parent) as temp:
        copy = Path(temp) / destination.name
        shutil.copyfile(speech, copy)
        copy.replace(destination)
    if sha256(destination) != sha256(speech):
        raise ValueError(f"{destination} differs from the generated speech")
    return {"path": "slides/SPEECH.md", "sha256": sha256(destination)}


def build(main_id, control_id, output, bound_dir=None, *, canonical_speech=False):
    history_dir, control_dir = run_dir(main_id), run_dir(control_id)
    evidence = Evidence()
    for path in verify_preregistration(DESIGN, ROOT):
        evidence.record(path)
    config, comparison_config = map(load_yaml, (DESIGN, COMPARISON))
    history, fits, sv, atm, ratio, values, raw = market(evidence, history_dir, DESIGN)
    _, control_fits, control_sv, control_atm, control_ratio, control, _ = market(evidence, control_dir, COMPARISON)
    if history["sample_design"] != HISTORICAL_LABEL:
        raise ValueError(f"{history_dir} is not the historical design")
    audit = evidence.json(history_dir / "forward_audit/manifest.json")
    if audit["decision"] != "supported":
        raise ValueError("The historical convention audit is not supported")
    evidence.outputs(history_dir / "forward_audit", audit, "data_audit.csv", "checks.csv", key="output_sha256")
    archive = history["archive_coverage"]
    values.update(paper_values())
    values.update(read_metadata())
    values.update(archive_iv_values(history_dir, config))
    values.update(forward_audit_values(history_dir, config))
    values.update({
        "run.id": history_dir.name, "run.path": "history",
        "history.panel": f"{values['us.n_trades']} trades on {values['us.n_wednesdays']} Wednesdays, {values['us.period']}",
        "history.archive": (f"{archive['archived_windows']:,}/{archive['expected_windows']:,} scheduled windows archived. "
                            f"{archive['documented_unavailable_windows']:,} documented unavailable."),
        "history.control.period": control["us.period"],
        "history.schedule.start": config["sample"]["start_date"],
        "history.atm": f"{numeric(atm, 'sigma_atm'):.2%}",
        "history.atm.n": f"{int(atm['n_calibration_trades']):,}",
        "history.control.atm": f"{numeric(control_atm, 'sigma_atm'):.3%}",
        "history.control.atm.n": f"{int(control_atm['n_calibration_trades']):,}",
        "history.control.panel": f"{control['us.n_trades']} trades on {control['us.n_wednesdays']} Wednesdays",
        "history.control.ratio": f"{control_ratio:.2f}",
        "history.sv.halflives": f"{numeric(sv['half_life_months'], 'options'):.2f} and {numeric(sv['half_life_months'], 'series'):.2f}",
        "history.paper.halflives": f"{values['paper.sv.options_half_life']} and {values['paper.sv.series_half_life']}",
        "control.n_trades": control["us.n_trades"], "control.n_wednesdays": control["us.n_wednesdays"],
        "control.sv.halflives": (f"{numeric(control_sv['half_life_months'], 'options'):.2f} and "
                                 f"{numeric(control_sv['half_life_months'], 'series'):.2f}"),
        "history.sv.beta_star": f"{float(fits['SV']['beta_star']):.3f}",
        "history.sv.beta_star_se": f"{float(fits['SV']['beta_star_se_bootstrap']):.3f}",
    })
    paths = [float(row["variance"]) for row in read_csv(
        evidence.record(history_dir / "variance_paths.csv", history["outputs"]["variance_paths.csv"]),
        {"model", "date", "variance"}) if row["model"] == "SV"]
    longrun = float(fits["SV"]["alpha"]) / float(fits["SV"]["beta_star"])
    values["history.sv.longrun"] = f"{longrun:.2f}"
    values["history.sv.longrun_multiple"] = f"{longrun / (sum(paths) / len(paths)):.1f}"
    overlap = panel_overlap(
        read_csv(evidence.record(history_dir / "panel_coverage.csv", history["outputs"]["panel_coverage.csv"]),
                 {"date", "n_retained"}),
        read_csv(control_dir / "panel_coverage.csv", {"date", "n_retained"}))
    if (overlap["history_weeks"] != int(raw["us.n_wednesdays"]) or overlap["history_trades"] != int(raw["us.n_trades"])
            or overlap["control_only_weeks"]):
        raise ValueError("Panel coverage does not reproduce the fitted panels")
    values.update({
        "overlap.weeks": f"{overlap['shared_weeks']}", "overlap.total": f"{overlap['history_weeks']}",
        "overlap.trades": f"{overlap['shared_trades']:,}", "overlap.history_trades": f"{overlap['history_trades']:,}",
        "overlap.share": f"{overlap['shared_trades'] / overlap['history_trades']:.1%}",
        "overlap.other": f"{overlap['history_weeks'] - overlap['shared_weeks']}",
        "overlap.first": overlap["first_shared"], "overlap.last": overlap["last_shared"],
        "overlap.span": (f"{overlap['shared_weeks']} of {overlap['history_weeks']} Wednesdays and "
                         f"{overlap['shared_trades'] / overlap['history_trades']:.1%} of trades fall in "
                         f"{overlap['first_shared']} to {overlap['last_shared']}"),
        "overlap.sentence": (
            f"The two-year control is not an independent sample: all {overlap['shared_weeks']} of its Wednesdays are "
            f"among the historical {overlap['history_weeks']}, carrying {overlap['shared_trades']:,} of "
            f"{overlap['history_trades']:,} historical trades "
            f"({overlap['shared_trades'] / overlap['history_trades']:.1%})."),
    })
    paper_numbers = load_yaml(ROOT / "src/paper_numbers.yaml")
    svjd2 = paper_numbers["table2"]["SVJD"]
    printed_share = svjd2["sqrt_vjump"] ** 2 / (svjd2["sqrt_vjump"] ** 2 + svjd2["sqrt_alpha_over_beta"] ** 2)
    shares = sorted((float(values["paper.free_jump_share"].rstrip("%")), 100 * printed_share))
    values["paper.free_jump_share"] = f"about {math.floor(shares[0])}–{math.ceil(shares[1] - 1e-9)}%"
    ticks = paper_numbers["table3"]["conditional_sd_range_pct"]
    per_tick = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?) price ticks",
                                              paper_numbers["table3"]["note"])[0]]
    reference = float(re.search(r"Values of \.(\d+)%", paper_numbers["table3"]["note"])[1]) / 100
    values["paper.residual_ticks"] = (f"about {math.floor(ticks[0] / reference * per_tick[0])}–"
                                      f"{math.ceil(ticks[1] / reference * per_tick[1])} ticks")
    fits_diff = (numeric(fits["SV"], "lnL") - numeric(fits["DVJD"], "lnL"))
    reduction = 1 - numeric(fits["SVJD"], "sse") / numeric(fits["SV"], "sse")
    control_reduction = 1 - numeric(control_fits["SVJD"], "sse") / numeric(control_fits["SV"], "sse")
    values["history.sv.fitgap"] = f"{fits_diff:,.1f}"
    values["history.sv.sse_gain"] = f"{reduction:.1%}"
    half_years = [row for row in read_csv(history_dir / "table4.csv", {"period", "model", "status"})
                  if row["period"] != "full_sample" and row["model"] == "SV"]
    small = sum(row["status"] == "insufficient_sample" for row in half_years)
    statuses = rows(history_dir / "table4_stability.csv", "model", {"status"})
    stability = {parameter: half_year_wald(half_years, parameter) for parameter in ("sigma_v", "beta_star")}
    full = [row["period"] for row in half_years if row["period"] in stability["sigma_v"]["periods"]]
    for parameter, tag in (("sigma_v", "sigma_v"), ("beta_star", "beta")):
        test = stability[parameter]
        values[f"history.stab.{tag}"] = f"χ²({test['df']}) = {test['chi2']:.1f}, p {p_relation(test['p'])}"
        values[f"history.stab.{tag}.chi2"] = f"{test['chi2']:.1f}"
        values[f"history.stab.{tag}.p"] = p_relation(test["p"])
        values[f"history.stab.{tag}.range"] = f"{min(test['estimates']):.2f}–{max(test['estimates']):.2f}"
    values["history.stab.df"] = f"{stability['sigma_v']['df']}"
    values["history.stab.periods"] = f"{full[0]} to {full[-1]}"
    values["history.stab.k"] = f"{len(full)}"
    values["history.stability"] = (
        f"The registered half-year test is incomplete ({small} of {len(half_years)} SV halves too sparse). "
        f"On the {len(full)} complete interior halves {full[0]}–{full[-1]} a diagonal Wald test rejects equal SV "
        f"σv ({values['history.stab.sigma_v']}) and β* ({values['history.stab.beta']})")
    if statuses["SV"]["status"] != "incomplete_halves":
        values["history.stability"] += f"; registered test status {statuses['SV']['status']}"
    paper = {row["id"]: row for row in read_comparisons(history_dir)}
    values["history.residual_sd"] = paper["R10"]["ours"].split(";")[0].replace("тиков", "ticks")
    specs = {specification("historical")}
    forward_table = forward_point_values(evidence, history_dir, values, specs)

    recovery_dir = RESULTS / "constrained_recovery"
    record = evidence.json(recovery_dir / "run_manifest.json")
    evidence.outputs(recovery_dir, record, "identification.json", "frequency_size.csv", "summary.csv", key="output_sha256")
    recovery = evidence.json(recovery_dir / "identification.json")
    if recovery["config_sha256"] != sha256(COMPARISON) or record["config_sha256"] != sha256(COMPARISON):
        raise ValueError("Known-design recovery must refer to the original two-year configuration")
    values.update(null_simulation_values(RESULTS, comparison_config, recovery))
    simulation_table_values(evidence, recovery_dir, recovery, values)
    status = inference(evidence, history_dir, config, values, raw, recovery, bound_dir, float(fits["SV"]["lnL"]))

    sources = upgrade_values(evidence, history_dir, history, values)
    extra_values(evidence, history_dir, control_dir, values)
    power = RESULTS / "timeseries"
    for name in ("power.csv", "power_design.csv", "power.png"):
        evidence.record(power / name)
    values.update({key: value for key, value in timeseries_values(RESULTS).items() if key.startswith("us.power.")})
    returns = evidence.record(RESULTS / "historical_sources/weekly_futures/table7.csv")
    moments = {row["sample"]: row for row in read_csv(returns, {"series", "sample", "excess_kurtosis", "n"})
               if row["series"] == "BTC_futures"}
    for sample, tag in (("all", "all"), ("without_largest_week", "ex")):
        values[f"us.t7.kurt_{tag}"] = f"{numeric(moments[sample], 'excess_kurtosis'):.2f}"
    values["history.returns.n"] = moments["all"]["n"]
    values["history.returns.outlier"] = moments["without_largest_week"]["excluded_date_end"].split()[0]
    for weeks in ("104", "385"):
        values[f"history.power.{weeks}"] = values[f"us.power.T{weeks}"]
    sources.update(variance=history_dir / "figure3_comparison.pdf", power=power / "power.png")
    pricing = RESULTS / "pricing/table1_fourier.csv"
    evidence.record(pricing)
    prices = read_csv(pricing, {"within_tolerance"})
    if len(prices) != 25 or any(row["within_tolerance"].lower() != "true" for row in prices):
        raise ValueError("The Table 1 Fourier benchmark must pass all 25 prices")
    values["history.table1.n"] = len(prices)
    values["paper.table1.american"] = f"{sum(len(row['p_approx']) + len(row['p_fd']) for row in paper_numbers['table1']['rows'])}"
    benchmark, values["us.table1.maxdiff"] = pricing_table(pricing.parent)

    comparison_table = table(("Measure", "Bates DM options", "Historical BTC"), widths=r"p{0.25\linewidth}p{0.27\linewidth}X", data=[
        ("Pseudo-likelihood ranking", paper["R3"]["paper"], values["us.lnL.ranking_text"]),
        ("SV volatility of variance", f"{values['paper.sv.options']} options / {values['paper.sv.series']} series",
         f"{values['us.sv.sigma_v_options']} options / {values['us.sv.sigma_v_series']} series"),
        ("Option-to-series ratio", f"{values['paper.sv.ratio']:.2f}×", f"{ratio:.2f}×"),
        ("SV half-lives (months)", values["history.paper.halflives"],
         f"{values['history.sv.halflives']}; control {values['control.sv.halflives']}"),
        ("Equal volatility of variance", f"Joint LR, p {values['paper.svc.p']}",
         f"Wald χ² {values['history.wald.sigma_v.chi2']}, z = {values['history.wald.sigma_v.z']}, "
         f"p {values['history.wald.sigma_v.pr']}"),
        *([("Joint SVC restriction", f"p {values['paper.svc.p']}", values["us.lr.svc.p"])]
          if values["us.lr.svc.p"] != "pending" else []),
        *([("Joint SVC restriction", f"p {values['paper.svc.p']}",
            f"Control: LR {values['control.r7.lr']}, p = {values['control.r7.p']} (floor; preset "
            f"{values['control.r7.threshold']} not met)")]
          if values["control.r7.available"] and values["us.lr.svc.p"] == "pending" else []),
        *([("Jumps given the restriction", f"p {values['paper.r9.p']}",
            f"Control: LR {values['control.r9.lr']}, p = {values['control.r9.p']}")]
          if values["control.r9.available"] else []),
        ("No jumps, weekly futures", f"p = {values['paper.t6.p_no_jumps_svjd']} (SVJD), {values['paper.t6.p_no_jumps']} (SVJDC)",
         f"LR {values['history.t6.lr']}, p ≤ {values['history.t6.p']} ({values['history.t6.weeks']} weeks)"),
        ("Option variance informative", f"cv1 = {values['paper.t6.cv1']}; cv1 = 0: p = {values['paper.t6.p_no_info']}",
         f"cv1 = {values['history.t6.cv1']}; LR {values['history.t6.r13.lr']}, p = {values['history.t6.r13.p']}"),
        ("Separate BTC presence test", "See Bates's joint test", {
            "pending": "Pending", "calibrated": f"p = {status.get('btc_jump_p')}",
            "conditional_upper_bound": f"Conditional p ≤ {status.get('btc_jump_p_upper')}",
        }[status["btc_jump"]]),
    ])
    control_table = table(("Measure", "Historical BTC", "Original two-year BTC"), [
        ("Market fit", values["history.panel"].split(", " + values["us.period"])[0], values["history.control.panel"]),
        ("Shared Wednesdays", f"{values['overlap.weeks']} of {values['overlap.total']} "
                              f"({values['overlap.trades']} trades, {values['overlap.share']})",
         f"all {values['overlap.weeks']}"),
        ("Initial ATM scale", f"{values['history.atm']} from {values['history.atm.n']} trades",
         f"{values['history.control.atm']} from {values['history.control.atm.n']} trades"),
        ("Model fit order", values["us.lnL.ranking_text"], control["us.lnL.ranking_text"]),
        ("SV volatility-of-variance ratio", f"{ratio:.2f}×", f"{control_ratio:.2f}×"),
        ("SV half-lives (months)", values["history.sv.halflives"], values["control.sv.halflives"]),
        ("SVJD SSE improvement over SV", f"{reduction:.2%}", f"{control_reduction:.2%}"),
    ])
    table2_table = table2_backup(history_dir / "table2.csv", paper_numbers["table2"], values)

    specs.add(specification("control"))
    robustness_table = spec_table(evidence, control_dir, values, specs)
    u3_table = estimator_table(evidence, control_dir, values, specs)
    r7_table = r7_forward_table(evidence, control_dir, values, specs)
    values.update(specification_values(specs))
    readme_block = readme_comparison(values, control, paper["R3"]["paper"], float(values["paper.sv.ratio"]), ratio,
                                     control_ratio, status, history_dir.name)
    template = evidence.record(ROOT / "slides/deck.tex")
    values.setdefault("paper.sv.ratio_text", f"{float(values['paper.sv.ratio']):.2f}")
    speech = evidence.record(SPEECH).read_text(encoding="utf-8")
    missing_values(PLACEHOLDER.findall(speech), values)
    speech = PLACEHOLDER.sub(lambda match: str(values[match[1]]), speech).replace(" · \n", "\n")
    qa = evidence.record(QA).read_text(encoding="utf-8")
    missing_values(PLACEHOLDER.findall(qa), values)
    qa = PLACEHOLDER.sub(lambda match: str(values[match[1]]), qa)
    for path in (Path(__file__), ROOT / "src/build_docs.py", ROOT / "src/paper_numbers.yaml",
                 ROOT / "slides/meta.yaml"):
        evidence.record(path)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".history-defense-", dir=output) as name:
        work = Path(name)
        slides = work / "slides"
        gen = slides / "gen"
        gen.mkdir(parents=True)
        figures = work / "results/history"
        figures.mkdir(parents=True)
        for key, path in sources.items():
            filename = key + path.suffix
            values[f"figure.{key}"] = filename
            shutil.copyfile(path, figures / filename)
        (gen / "values.tex").write_text("\\def\\historicalcontext{1}\n" + latex_macros(values), encoding="utf-8")
        for filename, content in (("table1", benchmark), ("replication_table", comparison_table),
                                  ("history_comparison", control_table), ("history_forward", forward_table),
                                  ("robustness_specs", robustness_table), ("estimators", u3_table),
                                  ("r7_forwards", r7_table), ("table2", table2_table)):
            (gen / f"{filename}.tex").write_text(content, encoding="utf-8")
        shutil.copyfile(template, slides / "deck.tex")
        pdf = slides / "Paper8_Defense.pdf"
        for _ in range(2):
            result = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-jobname=Paper8_Defense", "deck.tex"],
                cwd=slides, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
            )
            if result.returncode:
                raise RuntimeError(result.stdout)
        for path, digest in list(evidence.hashes.items()):
            evidence.record(path, digest)
        log = pdf.with_suffix(".log").read_text(encoding="utf-8")
        warnings = [line for line in log.splitlines() if "Overfull" in line or "Missing character" in line]
        if warnings:
            raise ValueError("Check slide layout and fonts: " + "\n".join(warnings))
        (slides / "SPEECH_EN.md").write_text(speech, encoding="utf-8")
        (slides / "QA_EN.md").write_text(qa, encoding="utf-8")
        manifest = {
            "history_run": main_id, "original_control_run": control_id, "inference": status,
            "input_sha256": evidence.recorded_inputs(),
            "output_sha256": {name: sha256(slides / name) for name in (pdf.name, "SPEECH_EN.md", "QA_EN.md")},
        }
        if canonical_speech:
            manifest["canonical_speech"] = publish_canonical_speech(slides / "SPEECH_EN.md", ROOT / "slides/SPEECH.md")
            update_readme(readme_block)
        (slides / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in (pdf.name, "SPEECH_EN.md", "QA_EN.md", "manifest.json"):
            (slides / name).replace(output / name)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-run", default="cuda-btc-historical-20261204")
    parser.add_argument("--original-control", default="cuda-btc-comparison-20261204")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--null-bound-dir", type=Path, help="Verified conditional CPU bound and null snapshot")
    args = parser.parse_args()
    output = args.output or run_dir(args.historical_run) / "defense"
    state = build(args.historical_run, args.original_control, output, args.null_bound_dir,
                  canonical_speech=args.output is None)
    print(f"Built {output} (SVC {state['svc']}, BTC jump test {state['btc_jump']})")


if __name__ == "__main__":
    main()
