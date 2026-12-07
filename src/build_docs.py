"""Build the README comparison, Beamer values and speech from one results folder."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import io
import json
import math
from pathlib import Path
import re

import yaml

from src.run_manifest import ROOT, run_dir, sha256


SPEECH_TEMPLATE = ROOT / "docs/presentation/speech.md"
PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")
SLIDE_TITLE = re.compile(r"^## Слайд (\d+) · (.+) \((\d+):(\d{2})\)$")
COMPARISON_BEGIN = "<!-- BEGIN GENERATED COMPARISON -->"
COMPARISON_END = "<!-- END GENERATED COMPARISON -->"
REQUIRED_COMPARISONS = {"R1", *(f"R{index}" for index in range(3, 15))}
FORWARD_LABELS = {"primary_index_times_basis": "index × basis", "nearest_futures_trade_5min": "nearest futures",
                  "call_put_parity": "call–put parity", "crossfit_iv_implied": "cross-fitted IV"}
FIGURE_SOURCES = {
    "smile": ("smile_example.pdf", "upgrades/smile_example.pdf"),
    "variance": ("figure3_comparison.pdf",),
    "power": ("power_curve.pdf", "timeseries/power.pdf", "timeseries/power.png"),
    "maturity": ("maturity_profile.pdf", "upgrades/maturity_profile.pdf"),
    "hedge": ("oos_hedge.pdf", "upgrades/oos_hedge.pdf"),
}
LATEX_LITERAL = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "$": r"\$",
    "%": r"\%", "&": r"\&", "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "≤": r"$\le$", "≥": r"$\ge$", "χ": r"$\chi$", "²": r"$^2$",
}


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_csv(path, required, *, allow_empty=()):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no data rows")
    nonempty = required.difference(allow_empty)
    for number, row in enumerate(rows, 2):
        if None in row or None in row.values() or any(not row[column].strip() for column in nonempty):
            raise ValueError(f"{path}:{number} has missing values or extra fields")
    return rows


def unique_values(directory):
    values, raw = {}, {}
    primary = directory / "speech_values.csv"
    stage_paths = [directory / stage / "speech_values.csv" for stage in ("simulations", "timeseries", "upgrades")]
    for path in [primary, *(path for path in stage_paths if path.is_file())]:
        for row in read_csv(path, {"key", "value"}):
            key = row["key"].strip()
            if not re.fullmatch(r"us\.[\w.]+", key) or key == "us.answer_sentence" or key in values:
                raise ValueError(f"{path} has an invalid or repeated key: {key!r}")
            values[key] = row["value"].strip()
            if values[key].lower() in {"nan", "inf", "+inf", "-inf"}:
                raise ValueError(f"{path} has a nonfinite value for {key}")
            raw[key] = (row.get("raw") or values[key]).strip()
    return values, raw


def read_comparisons(directory):
    path = directory / "paper_vs_us.csv"
    rows = read_csv(path, {"id", "metric", "paper", "ours", "comparison"})
    by_id = {}
    for row in rows:
        comparison_id = row["id"].strip()
        if not re.fullmatch(r"R(?:[1-9]|1[0-4])", comparison_id) or comparison_id in by_id:
            raise ValueError(f"{path} has an invalid or repeated comparison ID: {comparison_id!r}")
        by_id[comparison_id] = row
    missing = REQUIRED_COMPARISONS.difference(by_id)
    if missing:
        raise ValueError(f"{path} is missing comparisons: {', '.join(sorted(missing, key=lambda x: int(x[1:])))}")
    return [by_id[key] for key in sorted(by_id, key=lambda key: int(key[1:]))]


def numeric(raw, key):
    try:
        number = Decimal(raw[key])
    except (InvalidOperation, KeyError) as error:
        raise ValueError(f"Provide an unrounded numeric raw CSV value for {key}") from error
    if not number.is_finite():
        raise ValueError(f"Provide a finite raw CSV value for {key}")
    return number


def decision_p_text(p_value, cutoff):
    rounded = f"{p_value:.4g}"
    return rounded if (Decimal(rounded) < cutoff) == (p_value < cutoff) else str(p_value.normalize())


def speech_variant(values, raw, config):
    rule = config["speech"]["variant_a"]
    ratio_key = rule["ratio_key"]
    speech_key = "us.sv.ratio"
    if ratio_key in values and speech_key in values and numeric(raw, ratio_key) != numeric(raw, speech_key):
        raise ValueError(f"Conflicting raw values for {ratio_key} and {speech_key}")
    if ratio_key not in values and speech_key in values:
        values[ratio_key], raw[ratio_key] = values[speech_key], raw[speech_key]
    if ratio_key in values:
        values[speech_key], raw[speech_key] = values[ratio_key], raw[ratio_key]
    ratio = numeric(raw, ratio_key)
    p_value = numeric(raw, rule["p_key"])
    if ratio < 0 or not 0 <= p_value <= 1:
        raise ValueError("Speech decision expects a nonnegative variance ratio and a p-value in [0, 1]")
    choose_a = ratio > Decimal(str(rule["ratio_min_exclusive"])) and p_value < Decimal(str(rule["p_max_exclusive"]))
    return "A" if choose_a else "B"


def missing_values(wanted, values):
    missing = sorted(set(wanted).difference(values))
    if missing:
        raise ValueError(f"Missing generated values: {', '.join(missing)}")


def render_speech(template, values, variant, label):
    slides = template.index("## Слайд 1 ·")
    notes = template.index("## Правило выбора ответа")
    end = template.index("## Распределение по докладчикам")
    answer = re.search(rf"^- \*\*Вариант {variant}:\*\* «([^»]+)»$", template[notes:end], re.M)
    if not answer:
        raise ValueError(f"Speech template is missing the answer for variant {variant}")
    values["us.answer_sentence"] = answer[1]
    content = []
    for line in template[slides:notes].splitlines():
        branch = re.match(r"\*\*Вариант ([AB])\*\*.*?(\*\*Говорить:\*\*.*)", line)
        if branch:
            if branch[1] == variant:
                content.append(branch[2])
        else:
            content.append(line)
    source = "\n".join(content).rstrip()
    missing_values(PLACEHOLDER.findall(source), values)
    speech = PLACEHOLDER.sub(lambda match: str(values[match[1]]), source)
    if "{{" in speech or "}}" in speech:
        raise ValueError("Unresolved speech template syntax")
    return f"# Paper 8 · текст выступления\n\nПрогон `{label}`. Вариант {variant}.\n\n{speech}\n"


def timing_table(speech):
    table = []
    for line in speech.splitlines():
        title = SLIDE_TITLE.fullmatch(line)
        if title:
            slide, heading, minutes, seconds = title.groups()
            table.append([int(slide), heading, int(minutes) * 60 + int(seconds), 0])
        if line.startswith("**Говорить:**"):
            words = re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b", line.split("**Говорить:**", 1)[1])
            table[-1][3] += len(words)
    if [row[0] for row in table] != list(range(1, 15)) or any(row[3] == 0 for row in table):
        raise ValueError("Speech must include speaking text for each of the 14 slides")
    total_words = sum(row[3] for row in table)
    estimated_seconds = total_words * 60 / 140
    if estimated_seconds > 870:
        raise ValueError(f"Speech estimates to {estimated_seconds:.1f} seconds at 140 wpm (limit: 870)")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["slide", "title", "planned_seconds", "word_count", "estimated_seconds_at_140_wpm"])
    for slide, title, planned, count in table:
        writer.writerow([slide, title, planned, count, f"{count * 60 / 140:.1f}"])
    writer.writerow(["total", "", sum(row[2] for row in table), total_words, f"{estimated_seconds:.1f}"])
    return output.getvalue(), total_words, estimated_seconds


def paper_values():
    source = load_yaml(ROOT / "src/paper_numbers.yaml")
    table5 = source["table5"]
    table7 = source["table7"]
    free = source["table2"]["SVJD"]
    jump_variance = free["lam"] * ((math.log1p(free["kbar"]) - free["delta"] ** 2 / 2) ** 2 + free["delta"] ** 2)
    jump_share = jump_variance / (jump_variance + free["alpha"] / free["beta_star"])
    return {
        "paper.trades": f"{source['meta']['n_trades']:,}",
        "paper.wednesdays": source["meta"]["n_wednesdays"],
        "paper.sv.options": f"{table5['SV_options']['sigma_v']:.3f}",
        "paper.sv.series": f"{table5['SV_Vt_series']['sigma_v']:.3f}",
        "paper.sv.ratio": table5["headline_ratio_sigma_v_options_over_series"],
        "paper.sv.options_half_life": table5["SV_options"]["half_life_months"],
        "paper.sv.series_half_life": table5["SV_Vt_series"]["half_life_months"],
        "paper.svc.p": table5["lr_tests_p94"]["SV_joint"].split("p ")[1],
        "paper.cv1.p": f"{source['table6']['A_unconstrained']['SVJD']['p_no_info']:.3f}",
        "paper.jumps.frequency": table5["SVJDC_options"]["lam"],
        "paper.jumps.size": f"{table5['SVJDC_options']['delta']:.1%}",
        "paper.free_jump_frequency": free["lam"],
        "paper.free_jump_size": f"{free['delta']:.1%}",
        "paper.free_jump_share": f"{jump_share:.1%}",
        "paper.t7.kurt_all": f"{table7['bates_1984_1991_futures']['excess_kurtosis']:.2f}",
        "paper.t7.kurt_ex": f"{table7['excluding_plaza_week']['excess_kurtosis']:.2f}",
    }


def archive_iv_values(directory, config):
    sample = config["sample"]
    audit = sample["iv_audit"]
    path = directory / "forward_audit/data_audit.csv"
    if not path.is_file():
        path = directory / "data_audit/iv_conventions.csv"
    rows = read_csv(path, {"population", "forward", "convention", "matches", "venue_iv_available", "total_trades"})
    values = {
        "iv.original.required": f"{audit['min_matching_fraction_inclusive']:.0%}",
        "iv.original.error_pp": audit["max_abs_error_percentage_points_exclusive"],
    }
    for label, population in (("original", "all_inverse"), ("primary", f"{sample['primary_currency']}_primary_design")):
        candidates = [row for row in rows if row["population"] == population and int(row["venue_iv_available"]) > 0]
        if not candidates:
            if label == "original":
                raise ValueError(f"{path} has no archive-wide observations with venue IV")
            values.update({f"iv.{label}.{key}": "Unavailable" for key in ("with_iv", "all_fills")})
            continue
        best = max(candidates, key=lambda row: Decimal(row["matches"]) / Decimal(row["venue_iv_available"]))
        matches, denominator, total = (int(best[name]) for name in ("matches", "venue_iv_available", "total_trades"))
        if not 0 <= matches <= denominator <= total:
            raise ValueError(f"Invalid IV reconstruction counts for {population} in {path}")
        values.update({f"iv.{label}.{key}": value for key, value in {
            "matches": f"{matches:,}", "eligible": f"{denominator:,}", "all": f"{total:,}",
            "rate": f"{matches / denominator:.2%}", "all_rate": f"{matches / total:.2%}",
            "with_iv": f"{matches / denominator:.2%} ({matches:,}/{denominator:,})",
            "all_fills": f"{matches / total:.2%} ({matches:,}/{total:,})",
            "method": best["forward"].replace("_", " "),
        }.items()})
    return values


def forward_audit_values(directory, config):
    audit = directory / "forward_audit"
    amendment = load_yaml(ROOT / "docs/preregistration/forward_amendment.yaml")
    manifest = json.loads((audit / "manifest.json").read_text(encoding="utf-8"))
    sample = config["sample"]
    window = "-".join(time.split(":")[0] for time in sample["primary_window"])
    tests = {
        "synchronous_mark": "synchronous",
        "crossfit": "crossfit",
        "call_put": "callput",
        "native_exact": "native",
    }
    rows = read_csv(audit / "checks.csv", {"currency", "window", "convention", "check", "status",
                                        "matches", "covered", "eligible"})
    subgroup = {row["check"]: row for row in rows if row["currency"] == sample["primary_currency"]
                and row["window"] == window and row["convention"] == amendment["primary_convention"]}
    archive_windows, expected_windows = (manifest.get(key) for key in ("archived_windows", "expected_windows"))
    archive_scope = (f"{archive_windows:,}/{expected_windows:,} scheduled windows archived."
                     if archive_windows is not None and expected_windows is not None else "")
    native_dates = manifest.get("native_required_dates", [])
    native_design = ROOT / "docs/preregistration/native_evidence.yaml"
    native_rule = ""
    if native_dates and native_design.is_file():
        native = load_yaml(native_design)
        native_rule = (f"Native pass requires at least {native['min_covered_each_date']} exact matches to a ticker "
                       f"and {native['min_match_fraction_each_date']:.0%} IV agreement on each of {len(native_dates)} dates.")
    values = {
        "iv.original.archive_scope": archive_scope,
        "iv.corrected.decision": manifest["decision"].replace("_", " "),
        "iv.corrected.sample": f"{sample['primary_currency']}, {'–'.join(sample['primary_window'])} UTC",
        "iv.corrected.seconds": amendment["synchronous"]["max_abs_seconds"],
        "iv.corrected.gap_bp": amendment["call_put"]["max_side_median_gap_bp"],
        "iv.native.rule": native_rule,
    }
    for check, key in tests.items():
        row = subgroup[check]
        matched, covered, eligible = (int(row[name]) for name in ("matches", "covered", "eligible"))
        if not 0 <= matched <= covered <= eligible:
            raise ValueError(f"Invalid numerator or denominator for {check} in {audit / 'checks.csv'}")
        agreement = f"{matched / covered:.2%} ({matched:,}/{covered:,})" if covered else "Unavailable"
        coverage = f"{covered / eligible:.2%}" if eligible else "Unavailable"
        if eligible and 0 < covered / eligible < 0.0001:
            coverage = "<0.01%"
        values[f"iv.{key}.agreement"] = agreement
        values[f"iv.{key}.coverage"] = coverage
        values[f"iv.{key}.status"] = row["status"]
    return values


def simulation_values(directory, config):
    path = directory / "simulations/panel_summary.csv"
    if not path.is_file():
        return {}
    required = {"world", "svc_empirical_p_rate", "jump_empirical_p_rate"}
    rows = {row["world"]: row for row in read_csv(path, required)}
    sv = rows["SV"]
    count = int(numeric(sv, "jump_empirical_p_tested"))
    lower = numeric(sv, "jump_empirical_p_lo_95")
    upper = numeric(sv, "jump_empirical_p_hi_95")
    target = config.get("reporting", {}).get("simulation_size_check", {}).get("sv_repetitions", count)
    limit = ", preliminary" if count < target else ""
    return {
        "us.sims.J.reject_svc": f"{numeric(rows['J'], 'svc_empirical_p_rate'):.1%}",
        "us.sims.SV.size": f"{numeric(sv, 'svc_empirical_p_rate'):.1%}",
        "us.sims.SV.false_jump": f"{numeric(sv, 'jump_empirical_p_rate'):.1%}",
        "us.sims.SV.false_jump_ci": f"{lower:.1%} to {upper:.1%} (n = {count}{limit})",
    }


def timeseries_values(directory):
    values = {}
    series = directory / "timeseries"
    table_path = series / "table7.csv"
    if table_path.is_file():
        rows = read_csv(table_path, {"series", "sample", "n", "excess_kurtosis"})
        btc = {row["sample"]: row for row in rows if row["series"] == "BTC_futures"}
        if {"all", "without_largest_week"} <= btc.keys():
            full, trimmed = btc["all"], btc["without_largest_week"]
            values.update({
                "us.n_weeks_ts": full["n"],
                "us.t7.kurt_all": f"{numeric(full, 'excess_kurtosis'):.2f}",
                "us.t7.kurt_ex": f"{numeric(trimmed, 'excess_kurtosis'):.2f}",
                "us.t7.outlier_week": trimmed["excluded_date_end"].split()[0],
                "us.t7.outlier_ret": f"{numeric(trimmed, 'excluded_log_return'):+.1%} log return",
            })
    curve_path = series / "power.csv"
    if curve_path.is_file():
        curve = {row["n_weeks"]: row for row in read_csv(curve_path, {"n_weeks", "power"})}
        values.update({f"us.power.T{weeks}": f"{numeric(curve[weeks], 'power'):.1%}" for weeks in ("104", "385")})
    design_path = series / "power_design.csv"
    if design_path.is_file():
        estimate, = read_csv(design_path, {"method"})
        sentences = {
            "linear_interpolation": "Interpolating between the simulated sample sizes gives about {value:.1f} years to reach 80 percent power.",
            "reached_at_first_design": "The first design, at {value:.1f} years, already exceeds 80 percent power.",
            "not_reached_on_grid": "The test remains below 80 percent power at the longest design, at {value:.1f} years.",
        }
        fields = {"linear_interpolation": "years_to_80", "reached_at_first_design": "upper_years",
                  "not_reached_on_grid": "lower_years"}
        method = estimate["method"]
        values["us.power.years80_sentence"] = sentences[method].format(value=numeric(estimate, fields[method]))
    return values


def merge_btc_returns(directory, comparisons):
    reports = directory / "btc_returns"
    table6 = reports / "table6_tests.csv"
    table7 = reports / "table7.csv"
    if not table6.is_file() or not table7.is_file():
        return {}
    import pandas as pd
    from src.analysis_tables import return_comparison

    updates, speech = return_comparison(pd.read_csv(table6), pd.read_csv(table7))
    for row in comparisons:
        row.update(updates.get(row["id"], {}))
    result = {f"us.{key}": value for key, (value, _) in speech.items()}
    if "us.t7.outlier_week" in result:
        result["us.t7.outlier_week"] = result["us.t7.outlier_week"].split()[0]
    return result


def merge_upgrade_comparisons(directory, comparisons):
    path = directory / "upgrades/paper_vs_us.csv"
    if not path.is_file():
        return
    supplemental = read_csv(path, {"id", "ours", "comparison"})
    updates = {row["id"]: row for row in supplemental}
    if len(updates) != len(supplemental) or updates.keys() - {"R7", "R8", "R9"}:
        raise ValueError(f"{path} must have unique R7, R8, or R9 rows")
    for row in comparisons:
        if row["id"] in updates:
            extra = updates[row["id"]]
            row.update({name: extra[name] for name in ("ours", "comparison", "reason") if name in extra})


def load_evidence(path):
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    checksum = record.get("config_sha256")
    if checksum != sha256(ROOT / "config.yaml"):
        raise ValueError(f"{path} used a different preregistered configuration")
    return record


def null_simulation_values(directory, config, recovery):
    summary = recovery.get("size", {}).get("sv_vs_svjd", {})
    rules = config.get("reporting", {}).get("simulation_size_check", {})
    values = {
        "us.sims.SV.lr_count": "Unavailable",
        "us.sims.SV.lr_ci": "Unavailable",
        "us.sims.SV.false_jump_sentence": "The calibrated simulation false-rejection count is unavailable.",
        "us.sims.SV.free_share": "Unavailable",
        "us.sims.SV.free_share_sentence": "The average free-model jump share is unavailable.",
        "us.sims.SV.constrained_count": "Unavailable",
        "us.sims.SV.constrained_cutoff": rules.get("null_sqrt_vjump_diagnostic", "unavailable"),
        "us.sims.SV.constrained_sentence": "The constrained simulation exceedance rate is unavailable.",
        "us.sims.SV.recovery_sentence": "Constrained BTC jump-size recovery is unresolved.",
    }
    if summary.get("n", 0) > 0:
        n = summary["n"]
        planned = summary.get("requested", rules.get("sv_repetitions", n))
        ci = f"{summary['ci_low']:.2%} to {summary['ci_high']:.2%}"
        values["us.sims.SV.false_jump"] = f"{summary['rate']:.1%}"
        values["us.sims.SV.false_jump_ci"] = ci
        values["us.sims.SV.lr_ci"] = ci
        values["us.sims.SV.lr_count"] = f"{summary['events']}/{n} valid ({planned} planned)"
        values["us.sims.SV.false_jump_sentence"] = (
            f"The calibrated likelihood-ratio test rejected in {summary['events']} of {n} valid panels, "
            f"out of {planned} planned. The exact 95 percent interval is {ci}."
        )
    economic = recovery.get("sv_economic_exceedance", {}).get("constrained", {})
    if economic.get("n", 0) > 0:
        maximum = f"{rules['max_null_economic_exceedance_fraction']:.0%}"
        events, n, rate = economic["events"], economic["n"], f"{economic['rate']:.1%}"
        values["us.sims.SV.constrained_count"] = f"{events}/{n} ({rate}), limit {maximum}"
        values["us.sims.SV.constrained_sentence"] = (
            f"The constrained model exceeded the {rules['null_sqrt_vjump_diagnostic']} cutoff for the square root "
            f"of jump variance in {events} of {n} fits, or {rate}, against the allowed {maximum}."
        )
    status = recovery.get("size_identification_status")
    if status == "failed":
        values["us.sims.SV.recovery_sentence"] = "The recovery rule excludes a constrained BTC jump-size estimate."
    elif status == "passes":
        values["us.sims.SV.recovery_sentence"] = "A constrained BTC jump-size estimate also requires rejection in the BTC test."
    estimates = directory / "constrained_recovery/frequency_size.csv"
    if estimates.is_file():
        rows = read_csv(estimates, {"model", "success", "jump_share"}, allow_empty={"jump_share"})
        free = [numeric(row, "jump_share") for row in rows
                if row["model"] == "free" and row["success"].strip().lower() == "true"]
        if free:
            if not all(0 <= share <= 1 for share in free):
                raise ValueError(f"Invalid stationary jump share in {estimates}")
            share = f"{sum(free) / len(free):.2%}"
            values["us.sims.SV.free_share"] = share
            values["us.sims.SV.free_share_sentence"] = (
                f"The free SVJD fit assigned {share} of stationary variance to jumps on average."
            )
    return values


def primary_sensitivity_metrics(directory):
    path = directory / "forward_sensitivity/r3_r9.csv"
    if not path.is_file():
        return {}
    rows = read_csv(path, {"id", "currency", "method", "support", "status", "metric", "value"}, allow_empty={"value"})
    primary = {(row["id"], row["metric"]): row for row in rows if row["status"] == "ok"
               and row["currency"] == "BTC" and row["method"] == "primary_index_times_basis"
               and row["support"] == "method_specific"}
    return {key: numeric(row, "value") for key, row in primary.items() if key[0] in {"R7", "R8", "R9"}
            and key[1] not in {"reject_at_5pct", "joint_bootstrap_completed"}}


def report_primary_joint(primary, values, raw, comparisons, config):
    for row in comparisons:
        comparison_id = row["id"]
        if comparison_id not in {"R7", "R9"}:
            continue
        prefix = "svc" if comparison_id == "R7" else "jumps"
        lr = primary.get((comparison_id, f"{prefix}_lr"))
        p_value = primary.get((comparison_id, f"{prefix}_p"))
        if p_value is None or lr is None:
            continue
        cutoff = Decimal(str(config["speech"]["variant_a"]["p_max_exclusive"])) if comparison_id == "R7" else Decimal("0.05")
        p_text = decision_p_text(p_value, cutoff)
        row.update(ours=f"LR = {lr:.3g}, bootstrap p = {p_text}",
                   comparison=("Joint SV parameter restriction" if comparison_id == "R7" else "Joint SVC versus SVJDC"),
                   reason="Primary BTC forward and its own sample.")
        if comparison_id == "R7":
            values["us.lr.svc.p"], raw["us.lr.svc.p"] = p_text, str(p_value)


def primary_constrained_values(primary):
    share = primary.get(("R8", "svjdc_jump_share"))
    if share is not None and not 0 <= share <= 1:
        raise ValueError("Invalid constrained BTC jump share")
    fields = {"svjdc_lam": ("us.svjdc.lam", ".3g"), "svjdc_delta": ("us.svjdc.delta", ".1%"),
              "svjdc_sqrt_vjump": ("us.svjdc.sqrt_vjump", ".3f"), "svjdc_jump_share": ("us.svjdc.share", ".2%")}
    return {key: format(primary["R8", field], spec) for field, (key, spec) in fields.items()
            if ("R8", field) in primary}


def forward_variants(directory):
    path = directory / "forward_sensitivity/variants.csv"
    if not path.is_file():
        return {}
    rows = read_csv(path, {"currency", "method", "support", "status", "variant"}, allow_empty={"variant"})
    return {(row["method"], row["support"]): row["variant"] for row in rows
            if row["currency"] == "BTC" and row["status"] == "ok" and row["variant"] in ("A", "B")}


def variant_choices(variants, method):
    return [variants.get((method, scope), "unavailable") for scope in ("method_specific", "common")]


def forward_variant_sentence(variants):
    if not variants:
        return "Forward sensitivity A/B unavailable."
    blocks = [f"{label} {' / '.join(variant_choices(variants, method))}"
              for label, method in zip(("index", "futures", "parity", "cross-fit"), FORWARD_LABELS)]
    return "A/B by forward, own / common sample. " + ", ".join(blocks) + "."


def profile_summary(inference):
    if inference.get("profile_status") == "in_progress":
        return "The jump-share confidence set is still being computed."
    regions = inference.get("profile_accepted_grid_regions")
    if not regions:
        return "The jump-share confidence set is unavailable."
    confidence = inference["profile_confidence_level"]
    if not 0 < confidence < 1:
        raise ValueError("Invalid jump-share profile confidence level")
    accepted = []
    for region in regions:
        lower, upper = region["first_accepted"], region["last_accepted"]
        if not 0 <= lower <= upper <= 1:
            raise ValueError("Invalid jump-share profile region")
        accepted.append(f"{lower:.1%}" if lower == upper else f"{lower:.1%} to {upper:.1%}")
    return f"The {confidence:.0%} jump-share profile accepts " + ", ".join(accepted) + " on the evaluated grid."


def jump_reporting(directory, config, values, comparisons, primary=None):
    values["us.jump.presence_sentence"] = "Jump presence awaits the calibrated BTC test."
    if "reporting" not in config:
        values.update(null_simulation_values(directory, config, {}))
        return
    recovery = load_evidence(directory / "constrained_recovery/identification.json")
    inference = load_evidence(directory / "btc_jump_inference/jump_inference.json")
    values.update(null_simulation_values(directory, config, recovery))

    p_value = inference.get("p_value")
    if p_value is not None:
        p_value = numeric({"p_value": str(p_value)}, "p_value")
        if not 0 <= p_value <= 1:
            raise ValueError("The BTC jump test reports an invalid p-value")
    test_calibrated = (p_value is not None and isinstance(inference.get("jump_test_rejects"), bool)
                       and inference.get("status") == "ok" and inference.get("calibration_source") == "observed_btc_panel")
    cutoff = Decimal(str(config["reporting"]["jump_test_alpha"]))
    reject = test_calibrated and p_value < cutoff
    if test_calibrated and reject != inference["jump_test_rejects"]:
        raise ValueError("The BTC jump test decision disagrees with its p-value and preregistered threshold")
    identified = (recovery.get("constrained_size_recovery_passes") is True
                  and recovery.get("size_identification_status") == "passes")
    profile = profile_summary(inference)
    values["us.jump.profile_sentence"] = profile
    if test_calibrated:
        decision = "rejects zero jump intensity" if reject else "does not reject zero jump intensity"
        values["us.jump.test_sentence"] = f"The calibrated BTC bootstrap {decision} (p = {decision_p_text(p_value, cutoff)})."
        values["us.jump.presence_sentence"] = values["us.jump.test_sentence"]
        if not reject:
            values["us.jump.test_sentence"] += " " + profile
    else:
        values["us.jump.test_sentence"] = "The calibrated BTC jump test is unavailable."
        if inference:
            values["us.jump.presence_sentence"] = values["us.jump.test_sentence"]

    values["us.jump.free_share_sentence"] = "The BTC free-model jump-share comparison is unavailable."
    quantiles = inference.get("null_free_share_quantiles")
    observed = inference.get("observed_free_svjd_share")
    if test_calibrated and quantiles and observed is not None:
        low, center, high = (quantiles[key] for key in ("0.05", "0.5", "0.95"))
        if not (0 <= observed <= 1 and 0 <= low <= center <= high <= 1):
            raise ValueError("Invalid observed or fitted-null BTC jump shares")
        values["us.jump.free_share_sentence"] = (
            f"BTC free SVJD jump share {observed:.1%}. Fitted-SV null median {center:.1%} "
            f"and central 90% range {low:.1%} to {high:.1%}."
        )

    comparison = next(row for row in comparisons if row["id"] == "R8")
    required = ("us.svjdc.lam", "us.svjdc.delta")
    if reject and identified:
        for key, value in primary_constrained_values(primary or {}).items():
            values.setdefault(key, value)
    if reject and identified and all(key in values for key in required):
        frequency, dispersion = (values[key] for key in required)
        values["us.jump.size_sentence"] = f"The constrained model estimates {frequency} jumps per year with {dispersion} dispersion."
        comparison.update(ours=f"{frequency} jumps per year, {dispersion} dispersion",
                          comparison="BTC jump test rejects and constrained recovery passes.", reason=profile)
        if "us.svjdc.sqrt_vjump" in values:
            comparison["ours"] += f", √Vjump = {values['us.svjdc.sqrt_vjump']}"
        if "us.svjdc.share" in values:
            comparison["ours"] += f", {values['us.svjdc.share']} of stationary variance"
    else:
        for key in tuple(values):
            if key.startswith("us.svjdc."):
                del values[key]
        if not test_calibrated:
            reason = "the calibrated BTC test is unavailable"
        elif not reject:
            reason = "the calibrated BTC test did not reject zero jump intensity"
        elif identified:
            reason = "the constrained BTC fit is unavailable"
        elif recovery.get("size_identification_status") == "failed":
            reason = "constrained simulation recovery failed"
        else:
            reason = "the constrained recovery check is inconclusive"
        values["us.jump.size_sentence"] = f"The constrained jump size is unavailable because {reason}."
        if reject and not identified:
            values["us.jump.size_sentence"] = "Option prices support jump risk. Constrained recovery leaves its size unidentified."
        comparison.update(ours="Unavailable", comparison=reason.capitalize() + ".",
                          reason=values["us.jump.test_sentence"] + (" " + profile if reject else ""))


def comparison_csv(comparisons):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["id", "metric", "paper", "ours", "comparison", "reason"],
                            lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(comparisons)
    return output.getvalue()


def format_latex(value):
    return "".join(LATEX_LITERAL.get(char, char) for char in str(value))


def latex_macros(values):
    lines = ["% Generated by src/build_docs.py"]
    for key, value in sorted(values.items()):
        value = value if key in {"run.path", "team.repository"} or key.startswith("figure.") else format_latex(value)
        lines.append(rf"\expandafter\def\csname v@{key}\endcsname{{{value}}}")
    return "\n".join(lines) + "\n"


def read_metadata():
    metadata = load_yaml(ROOT / "slides/meta.yaml")
    team = metadata["team"]
    if not isinstance(team, list) or not team or any(not isinstance(member, str) or not member.strip() for member in team):
        raise ValueError("slides/meta.yaml must contain the confirmed team roster")
    repository = metadata.get("repository_url") or ""
    if repository and not re.fullmatch(r"https://[a-zA-Z0-9._/-]+", repository):
        raise ValueError("Invalid repository URL in slides/meta.yaml")
    speakers = metadata.get("speakers", {})
    for slide, speaker in speakers.items():
        if slide not in range(1, 15) or speaker not in team:
            raise ValueError(f"Invalid speaker assignment for slide {slide} in slides/meta.yaml")
    values = {"team.names": ", ".join(team), "team.repository": repository}
    values.update({f"team.speaker.{slide}": speakers.get(slide, "") for slide in range(1, 15)})
    return values


def markdown_cell(value):
    return " ".join((value or "").split()).replace("|", r"\|")


def forward_section(directory, run_id, variants):
    path = directory / "forward_sensitivity/coverage.csv"
    if not path.is_file():
        return []
    counts = {row["method"]: row for row in read_csv(path, {"method", "n_retained", "n_common"})}
    table = ["", "### Four forward definitions on the BTC panel", "",
             "| Forward | Method trades | Shared trades | A/B, method sample | A/B, shared sample |",
             "|---|---:|---:|---|---|"]
    for method, label in FORWARD_LABELS.items():
        row = counts[method]
        retained, common = (int(row[key]) for key in ("n_retained", "n_common"))
        own, shared = variant_choices(variants, method)
        table.append(f"| {label} | {retained:,} | {common:,} | {own} | {shared} |")
    path = f"results/{run_id}/forward_sensitivity"
    table.extend(("", f"[R3–R9 by forward and support]({path}/r3_r9.csv) · "
                      f"[Changes from primary forward]({path}/changes.csv)"))
    return table


def update_readme(readme, comparisons, run_id, sensitivity_section):
    columns = ("id", "metric", "paper", "ours", "comparison", "reason")
    table = [f"Run `{run_id}`. [Comparison CSV](results/{run_id}/paper_vs_us_complete.csv).", "",
             "| ID | Measure | Bates | This study | Comparison | Explanation |",
             "|---|---|---|---|---|---|"]
    table.extend("| " + " | ".join(markdown_cell(row.get(column)) for column in columns) + " |"
                 for row in comparisons)
    table.extend(sensitivity_section)
    if readme.count(COMPARISON_BEGIN) != 1 or readme.count(COMPARISON_END) != 1:
        raise ValueError("README comparison markers are missing or repeated")
    prefix, _, tail = readme.partition(COMPARISON_BEGIN)
    _, separator, suffix = tail.partition(COMPARISON_END)
    if not separator:
        raise ValueError("README comparison markers are out of sequence")
    return prefix + COMPARISON_BEGIN + "\n\n" + "\n".join(table) + "\n\n" + COMPARISON_END + suffix


def latex_table(comparisons, values):
    paper = {row["id"]: row["paper"] for row in comparisons}
    rows = [r"\begin{tabularx}{\linewidth}{@{}lXX@{}}", r"\toprule",
            r"Measure & Bates & This study \\", r"\midrule"]
    main = (
        ("Model fit order", paper["R3"], values["us.lnL.ranking_text"]),
        ("Volatility-of-variance ratio", values["paper.sv.ratio"], values["us.sv.ratio"]),
        ("SVC test p-value", values["paper.svc.p"], values["us.lr.svc.p"]),
        ("Variance information p-value", values["paper.cv1.p"], values["us.cv1.p"]),
    )
    rows.extend(" & ".join(map(format_latex, row)) + r" \\" for row in main)
    return "\n".join(rows + [r"\bottomrule", r"\end{tabularx}", ""])


def pricing_table(directory):
    path = directory / "table1_fourier.csv"
    columns = {"table_row", "strike_cents", "paper_p_fourier_cents", "our_p_fourier_cents", "abs_diff_cents"}
    prices = {}
    maximum = Decimal(0)
    for row in read_csv(path, columns):
        case = int(row["table_row"])
        strike = numeric(row, "strike_cents")
        if (case, strike) in prices:
            raise ValueError(f"{path} repeats Table 1 case {case}, strike {strike}")
        maximum = max(maximum, numeric(row, "abs_diff_cents"))
        paper = numeric(row, "paper_p_fourier_cents")
        ours = numeric(row, "our_p_fourier_cents")
        prices[case, strike] = f"{paper:.3f} / {ours:.5f}"
    cases = sorted({case for case, _ in prices})
    strikes = sorted({strike for _, strike in prices})
    if len(cases) != 5 or len(strikes) != 5 or len(prices) != 25 or maximum > Decimal("0.0005"):
        raise ValueError(f"{path} does not contain all 25 passing Fourier benchmark prices")
    rows = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
            "Case & " + " & ".join(f"{strike:g}" for strike in strikes) + r" \\", r"\midrule"]
    rows.extend(f"{case} & " + " & ".join(prices[case, strike] for strike in strikes) + r" \\" for case in cases)
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", ""]), f"{maximum:.6f}"


def figure_paths(directory):
    return {f"figure.{name}": next((path for path in candidates if (directory / path).is_file()), candidates[0])
            for name, candidates in FIGURE_SOURCES.items()}


def check_figures(directory):
    invalid = []
    for name in figure_paths(directory).values():
        path = directory / name
        signature = b"%PDF-" if path.suffix == ".pdf" else b"\x89PNG\r\n\x1a\n"
        try:
            with path.open("rb") as source:
                if source.read(len(signature)) != signature:
                    invalid.append(f"{path} (invalid {path.suffix} file)")
        except FileNotFoundError:
            invalid.append(f"{path} (pending)")
    if invalid:
        raise ValueError("Unusable slide figures: " + ", ".join(invalid))


def build(run_id):
    directory = run_dir(run_id)
    values, raw = unique_values(directory)
    table1, values["us.table1.maxdiff"] = pricing_table(directory)
    config = load_yaml(ROOT / "config.yaml")
    comparisons = read_comparisons(directory)
    merge_upgrade_comparisons(directory, comparisons)
    primary = primary_sensitivity_metrics(directory)
    report_primary_joint(primary, values, raw, comparisons, config)
    values.update(merge_btc_returns(directory, comparisons))
    for generated in (simulation_values(directory, config), timeseries_values(directory)):
        for key, value in generated.items():
            values.setdefault(key, value)
    jump_reporting(directory, config, values, comparisons, primary)
    values.update(paper_values())
    variant = speech_variant(values, raw, config)
    speech = render_speech(SPEECH_TEMPLATE.read_text(encoding="utf-8"), values, variant, run_id)
    timing, total_words, duration = timing_table(speech)
    values.update(archive_iv_values(directory, config))
    values.update(forward_audit_values(directory, config))
    variants = forward_variants(directory)
    values["iv.variants"] = forward_variant_sentence(variants)
    values.update(read_metadata())
    values.update({"run.id": run_id, "run.path": run_id, "speech.variant": variant})
    values.update(figure_paths(directory))
    deck = (ROOT / "slides/deck.tex").read_text(encoding="utf-8")
    missing_values(re.findall(r"\\V\{([\w.]+)\}", deck), values)
    readme = ROOT / "README.md"
    outputs = {
        readme: update_readme(readme.read_text(encoding="utf-8"), comparisons, run_id,
                              forward_section(directory, run_id, variants)),
        directory / "paper_vs_us_complete.csv": comparison_csv(comparisons),
        ROOT / "slides/SPEECH.md": speech,
        ROOT / "slides/gen/values.tex": latex_macros(values),
        ROOT / "slides/gen/replication_table.tex": latex_table(comparisons, values),
        ROOT / "slides/gen/table1.tex": table1,
        ROOT / "slides/gen/speech_timing.csv": timing,
    }
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    print(f"Built documents for {run_id}, variant {variant}: {total_words} English words, "
          f"{duration / 60:.2f} min at 140 wpm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="replication")
    parser.add_argument("--check-figures", action="store_true")
    args = parser.parse_args()
    try:
        if args.check_figures:
            check_figures(run_dir(args.run_id))
        else:
            build(args.run_id)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
