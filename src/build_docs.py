"""Build the README comparison, Beamer values and speech from one results folder."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import io
from pathlib import Path
import re

import yaml

from src.run_manifest import ROOT, run_dir


SPEECH_TEMPLATE = ROOT / "docs/presentation/speech.md"
PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")
SLIDE_TITLE = re.compile(r"^## Слайд (\d+) · (.+) \((\d+):(\d{2})\)$")
COMPARISON_BEGIN = "<!-- BEGIN GENERATED COMPARISON -->"
COMPARISON_END = "<!-- END GENERATED COMPARISON -->"
REQUIRED_COMPARISONS = {"R1", *(f"R{index}" for index in range(3, 15))}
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
}


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no data rows")
    for number, row in enumerate(rows, 2):
        if None in row or any(not (row[column] or "").strip() for column in required):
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
    speech = PLACEHOLDER.sub(lambda match: values[match[1]], source)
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
    return {
        "paper.trades": f"{source['meta']['n_trades']:,}",
        "paper.wednesdays": source["meta"]["n_wednesdays"],
        "paper.sv.options": f"{table5['SV_options']['sigma_v']:.3f}",
        "paper.sv.series": f"{table5['SV_Vt_series']['sigma_v']:.3f}",
        "paper.sv.options_half_life": table5["SV_options"]["half_life_months"],
        "paper.sv.series_half_life": table5["SV_Vt_series"]["half_life_months"],
        "paper.svc.p": table5["lr_tests_p94"]["SV_joint"].split("p ")[1],
        "paper.jumps.frequency": table5["SVJDC_options"]["lam"],
        "paper.jumps.size": f"{table5['SVJDC_options']['delta']:.1%}",
        "paper.t7.kurt_all": f"{table7['bates_1984_1991_futures']['excess_kurtosis']:.2f}",
        "paper.t7.kurt_ex": f"{table7['excluding_plaza_week']['excess_kurtosis']:.2f}",
    }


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


def update_readme(readme, comparisons, run_id):
    columns = ("id", "metric", "paper", "ours", "comparison", "reason")
    table = [f"Run `{run_id}`. [Comparison CSV](results/{run_id}/paper_vs_us.csv).", "",
             "| ID | Measure | Bates | This study | Comparison | Explanation |",
             "|---|---|---|---|---|---|"]
    table.extend("| " + " | ".join(markdown_cell(row.get(column)) for column in columns) + " |"
                 for row in comparisons)
    if readme.count(COMPARISON_BEGIN) != 1 or readme.count(COMPARISON_END) != 1:
        raise ValueError("README comparison markers are missing or repeated")
    prefix, _, tail = readme.partition(COMPARISON_BEGIN)
    _, separator, suffix = tail.partition(COMPARISON_END)
    if not separator:
        raise ValueError("README comparison markers are out of sequence")
    return prefix + COMPARISON_BEGIN + "\n\n" + "\n".join(table) + "\n\n" + COMPARISON_END + suffix


def latex_table(comparisons):
    wanted = {"R3", "R5", "R7", "R9", "R13"}
    rows = [r"\begin{tabularx}{\linewidth}{@{}lXXX@{}}", r"\toprule",
            r"ID & Bates & This study & Comparison \\", r"\midrule"]
    rows.extend(" & ".join(format_latex(row[key]) for key in ("id", "paper", "ours", "comparison")) + r" \\"
                for row in comparisons if row["id"] in wanted)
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
    variant = speech_variant(values, raw, config)
    speech = render_speech(SPEECH_TEMPLATE.read_text(encoding="utf-8"), values, variant, run_id)
    timing, total_words, duration = timing_table(speech)
    comparisons = read_comparisons(directory)
    values.update(paper_values())
    values.update(read_metadata())
    values.update({"run.id": run_id, "run.path": run_id, "speech.variant": variant})
    values.update(figure_paths(directory))
    deck = (ROOT / "slides/deck.tex").read_text(encoding="utf-8")
    missing_values(re.findall(r"\\V\{([\w.]+)\}", deck), values)
    readme = ROOT / "README.md"
    outputs = {
        readme: update_readme(readme.read_text(encoding="utf-8"), comparisons, run_id),
        ROOT / "slides/SPEECH.md": speech,
        ROOT / "slides/gen/values.tex": latex_macros(values),
        ROOT / "slides/gen/replication_table.tex": latex_table(comparisons),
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
