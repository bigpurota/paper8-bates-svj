import json

import pytest

from src import build_history_deck
from src.build_history_deck import Evidence, conditional_jump_bound, inference, publish_canonical_speech
from src.fit_progress import write_checked
from src.run_manifest import sha256


def test_published_speech_is_identical(tmp_path):
    speech = tmp_path / "SPEECH_EN.md"
    speech.write_bytes("English script\nσ_v = 1.37\n".encode())
    canonical = tmp_path / "SPEECH.md"
    canonical.write_text("Old script")

    receipt = publish_canonical_speech(speech, canonical)

    assert canonical.read_bytes() == speech.read_bytes()
    assert receipt == {"path": "slides/SPEECH.md", "sha256": sha256(speech)}


def test_pending_tests_keep_the_historical_speech_unclassified(tmp_path):
    values = {}
    status = inference(Evidence(), tmp_path, {}, values, {}, {"size_identification_status": "failed"}, None, 1.0)

    assert status == {"svc": "pending", "btc_jump": "pending", "speech_variant": None}
    assert "pending" in values["us.jump.test_sentence"]
    assert "simulation recovery failed" in values["us.jump.size_sentence"]


def test_conditional_bound_counts_failed_and_larger_draws(tmp_path):
    source = {"src/btc_jump_inference.py": "source"}
    initial = {"panel_sha256": "panel", "stock_key": "run", "q0_point_sha256": "point",
               "observed_initial_lr": 10., "stock_source_sha256": source["src/btc_jump_inference.py"]}
    (tmp_path / "null_draws.csv").write_text(
        "replication,share_fixed,lr\n" + "".join(f"{i},0,1.0\n" for i in range(1, 19))
        + "19,0,10.5\n20,0,\n"
    )
    (tmp_path / "observed_null_fit.csv").write_text("share_fixed,loglik\n0,100\n")
    (tmp_path / "null_variance.csv").write_text("date,variance\n2026-01-07,0.3\n")
    checkpoint = {"sha256": sha256(tmp_path / "null_draws.csv")}
    write_checked(tmp_path / "null_snapshot.json", {
        "panel_sha256": "panel", "stock_key": "run", "point_sha256": "point", "source_sha256": source,
        "checkpoint": checkpoint, "status": "draw_checkpoint_only",
        "outputs": {path.name: sha256(path) for path in tmp_path.glob("*.csv")},
    })
    bound = {"status": "conditional_upper_bound", "checkpoint": checkpoint, "initial": initial,
             "threshold_tolerance": 1e-8, "repetitions": 20, "completed": 19, "failures": 1,
             "minimum_completion_met": True, "exceedances_at_initial_lr": 1, "p_upper_bound": 3 / 21}
    path = tmp_path / "null_p_upper_bound.json"
    write_checked(path, bound)

    assert conditional_jump_bound(Evidence(), tmp_path, 20, 100., 1) == (3, 21)
    write_checked(path, bound | {"p_upper_bound": 1 / 21})
    with pytest.raises(ValueError, match="does not reproduce"):
        conditional_jump_bound(Evidence(), tmp_path, 20, 100., 1)


def test_joint_calibration_selects_variant_independently_of_btc_presence(tmp_path, monkeypatch):
    monkeypatch.setattr(build_history_deck, "ROOT", tmp_path)
    design = tmp_path / "historical.yaml"
    monkeypatch.setattr(build_history_deck, "DESIGN", design)
    design.write_text("test-only frozen design\n")
    audit = tmp_path / "forward_audit/manifest.json"
    audit.parent.mkdir()
    audit.write_text("{}\n")
    inputs = {path.relative_to(tmp_path).as_posix(): sha256(path) for path in (design, audit)}
    manifest = {"input_sha256": inputs, "sample_design": "historical_post_request"}
    sensitivity = tmp_path / "forward_sensitivity"
    sensitivity.mkdir()
    sensitivities = sensitivity / "r3_r9.csv"
    sensitivities.write_text(
        "id,currency,method,support,status,metric,value\n"
        "R7,BTC,primary_index_times_basis,method_specific,ok,svc_p,0.049999\n"
        "R8,BTC,primary_index_times_basis,method_specific,ok,svjdc_lam,13.7\n"
        "R8,BTC,primary_index_times_basis,method_specific,ok,svjdc_delta,0.12\n"
    )
    variants = sensitivity / "variants.csv"
    variants.write_text("currency,method,support,status,variant\nBTC,primary_index_times_basis,method_specific,ok,A\n")
    (sensitivity / "manifest.json").write_text(json.dumps(
        manifest | {"outputs": {path.name: sha256(path) for path in (sensitivities, variants)}}))
    jump = tmp_path / "btc_jump_inference"
    jump.mkdir()
    report = jump / "jump_inference.json"
    report.write_text(json.dumps({
        "status": "ok", "calibration_source": "observed_btc_panel", "config_sha256": sha256(design),
        "p_value": 0.075, "jump_test_rejects": False,
    }))
    (jump / "manifest.json").write_text(json.dumps(
        manifest | {"run_id": tmp_path.name, "outputs": {report.name: sha256(report)}}))
    config = {"speech": {"variant_a": {"ratio_key": "us.sv.ratio", "p_key": "us.lr.svc.p",
                                       "ratio_min_exclusive": 2, "p_max_exclusive": 0.05}},
              "reporting": {"jump_test_alpha": 0.05}}
    values, raw = {"us.sv.ratio": "3.19"}, {"us.sv.ratio": "3.19"}
    recovery = {"size_identification_status": "passes", "constrained_size_recovery_passes": True}

    record = inference(Evidence(), tmp_path, config, values, raw, recovery, None, 100.)

    assert record["speech_variant"] == "A"
    assert values["us.lr.svc.p"] == "p = 0.049999"
    assert "does not reject" in values["us.jump.test_sentence"]
    assert "13.7" not in values["us.jump.size_sentence"]


def test_lower_bounds_round_down_and_tiny_p_values_are_not_printed():
    from src.build_history_deck import floor_percent, p_relation
    assert floor_percent(0.63938) == "63.9%"
    assert floor_percent(0.6399999) == "63.9%"
    assert p_relation(4.55e-22) == "< 0.001"
    assert p_relation(0.0849) == "= 0.085"


def test_half_year_wald_uses_complete_interior_halves():
    from scipy.stats import chi2
    from src.build_history_deck import half_year_wald
    def half(period, x, se, weeks=26, status="ok", bounds=""):
        return {"period": period, "status": status, "at_bounds": bounds, "n_wednesdays": str(weeks),
                "sigma_v": str(x), "sigma_v_se_cluster": str(se)}
    rows = [half("2024-H2", 4.0, 1.4, weeks=5, bounds="sigma_v"), half("2025-H1", 1.0, 0.1),
            half("2025-H2", 2.0, 0.2), half("2026-H1", 1.5, 0.1), half("2023-H1", 3.0, 0.1, weeks=2),
            half("2019-H1", 0, 0, status="insufficient_sample")]

    test = half_year_wald(rows, "sigma_v")

    weights = [100, 25, 100]
    mean = (100 * 1.0 + 25 * 2.0 + 100 * 1.5) / 225
    expected = sum(w * (x - mean) ** 2 for w, x in zip(weights, (1.0, 2.0, 1.5)))
    assert test["periods"] == ["2025-H1", "2025-H2", "2026-H1"] and test["df"] == 2
    assert test["chi2"] == pytest.approx(expected)
    assert test["p"] == pytest.approx(chi2.sf(expected, 2))
    assert half_year_wald(rows[:1], "sigma_v") is None


def test_panel_overlap_counts_shared_wednesdays_and_trades():
    from src.build_history_deck import panel_overlap
    history = [{"date": f"{d} 00:00:00+00:00", "n_retained": str(n)} for d, n in
               (("2019-05-01", 10), ("2024-12-04", 100), ("2024-12-11", 50), ("2026-12-02", 0))]
    control = [{"date": f"{d} 00:00:00+00:00", "n_retained": str(n)} for d, n in
               (("2024-12-04", 90), ("2024-12-11", 40))]

    overlap = panel_overlap(history, control)

    assert overlap["history_weeks"] == 3 and overlap["shared_weeks"] == 2
    assert overlap["history_trades"] == 160 and overlap["shared_trades"] == 150
    assert overlap["control_only_weeks"] == 0
    assert (overlap["first_shared"], overlap["last_shared"]) == ("2024-12-04", "2024-12-11")


def test_u1_band_t_is_two_way_clustered_and_signed():
    import math
    from src.build_history_deck import u1_band_tests, u1_text
    rows = []
    for i, (days, d) in enumerate([(1, -1.0), (1.5, -3.0), (1.2, -2.0), (10, 1.0), (12, 2.0), (20, 1.5),
                                   (40, .1), (50, -.1), (100, .1), (120, -.1), (200, .1), (300, -.2)]):
        rows.append({"status": "ok", "date": f"2025-01-{i % 3 + 1:02d}", "expiry": f"E{i}", "maturity_days": str(days),
                     "market_excess_kurtosis": "0", "sv_strip_excess_kurtosis": str(max(d, 0) + 0.5),
                     "svjd_strip_excess_kurtosis": str(max(-d, 0) + 0.5)})
    rows.append({"status": "failed", "date": "x", "expiry": "y", "maturity_days": "1", "market_excess_kurtosis": "",
                 "sv_strip_excess_kurtosis": "", "svjd_strip_excess_kurtosis": ""})

    tests = u1_band_tests(rows)

    band = tests["0–2"]
    diffs = [-1.0, -3.0, -2.0]
    mean = sum(diffs) / 3
    # one strip per expiry and per date here, so the two-way variance reduces to the date-clustered one
    variance = sum((d - mean) ** 2 for d in diffs) / 9
    assert band["n"] == 3 and band["mean"] == pytest.approx(mean)
    assert band["t"] == pytest.approx(mean / math.sqrt(variance))
    assert tests["7–30"]["t"] > 0 and band["t"] < 0
    text = u1_text(tests)
    assert text["history.u1.short_result"].startswith("SV is closer at 0–2 days")
    assert "SVJD is closer at 7–30 days" in text["history.u1.short_result"]


def test_recovery_sentence_reports_both_the_failure_and_the_recovery():
    from src.build_history_deck import recovery_failure_sentence
    recovery = {"size_identification_status": "failed", "rules": {"max_null_economic_exceedance_fraction": 0.2},
                "sv_economic_exceedance": {"constrained": {"events": 72, "n": 98}},
                "coverage": {"lambda": {"events": 20, "n": 20}, "delta": {"events": 19, "n": 20}}}

    sentence = recovery_failure_sentence(recovery)

    assert "72/98 panels (limit 20%)" in sentence and "20/20 and 19/20" in sentence


def test_table2_backup_does_not_print_estimates_for_parameters_at_bounds(tmp_path):
    from src.build_history_deck import table2_backup
    path = tmp_path / "table2.csv"
    header = ("model,status,at_bounds,lnL,alpha,alpha_se_cluster,beta_star,beta_star_se_cluster,sigma_v,"
              "sigma_v_se_cluster,rho,rho_se_cluster,lam,lam_se_cluster,kbar,kbar_se_cluster,delta,delta_se_cluster,"
              "half_life_months\n")
    body = "".join(f"{m},ok,,{i},,,,,,,,,,,,,,,\n" for i, m in enumerate(("BS", "DV", "DVJD", "SV")))
    body += "SVJD,ok,beta,10,0.28,0.05,0.001,0.38,2.1,0.17,-0.09,0.06,20.3,3.8,-0.02,0.006,0.067,0.006,8317.8\n"
    path.write_text(header + body)
    paper = {m: {"lnL": 1.0} for m in ("BS", "DV", "DVJD", "SV")}
    paper["SVJD"] = {"lnL": 2.0, "beta_star": 0.78, "beta_star_se": 0.02, "half_life_months": 10.6}
    values = {}

    latex = table2_backup(path, paper, values)

    assert "8317" not in latex and "n/a" in latex and "at bound" in latex and "(0.380)" not in latex
    assert values["table2.svjd_beta"] == "0.001"


def test_table2_backup_withholds_btc_jump_size_but_keeps_intensity(tmp_path):
    from src.build_history_deck import table2_backup
    path = tmp_path / "table2.csv"
    header = ("model,status,at_bounds,lnL,alpha,alpha_se_cluster,beta_star,beta_star_se_cluster,sigma_v,"
              "sigma_v_se_cluster,rho,rho_se_cluster,lam,lam_se_cluster,kbar,kbar_se_cluster,delta,delta_se_cluster,"
              "half_life_months\n")
    body = "".join(f"{m},ok,,{i},,,,,,,,,,,,,,,\n" for i, m in enumerate(("BS", "DV", "SV")))
    body += "DVJD,ok,,5,,,,,,,,,7.77,1.11,-0.289,0.044,0.952,0.081,\n"
    body += "SVJD,ok,,10,0.28,0.05,0.5,0.1,2.1,0.17,-0.09,0.06,20.28,3.757,-0.022,0.0061,0.067,0.0062,8.0\n"
    path.write_text(header + body)
    paper = {m: {"lnL": 1.0} for m in ("BS", "DV", "DVJD", "SV")}
    paper["SVJD"] = {"lnL": 2.0, "delta": 0.333, "delta_se": 0.01}

    latex = table2_backup(path, paper, {})

    btc_rows = [line for line in latex.splitlines() if line.startswith(" & BTC")]
    assert len(btc_rows) == 5
    for number in ("-0.289", "0.952", "0.044", "0.081", "-0.022", "0.067", "0.006"):
        assert all(number not in line for line in btc_rows), number
    assert sum(line.count("n.r.") for line in btc_rows) == 4
    assert "20.28" in latex and "7.77" in latex and "0.333" in latex


def test_specification_count_merges_designs_reached_twice():
    from src.build_history_deck import specification, specification_values
    specs = {specification("historical"), specification("control")}
    specs |= {specification("historical", forward=f, support=s) for f in ("primary_index_times_basis", "parity")
              for s in ("method_specific", "common")}
    specs |= {specification("control", forward=f, support=s) for f in ("primary_index_times_basis", "parity")
              for s in ("method_specific", "common")}
    specs |= {specification("control", currency=c, window=w) for c in ("BTC", "ETH") for w in ("primary", "robustness")}
    specs |= {specification("control", estimator=e) for e in ("ols", "gls", "iv_weighted")}

    values = specification_values(specs)

    assert (values["spec.count"], values["spec.count.history"], values["spec.count.control"]) == ("13", "4", "9")
    with pytest.raises(ValueError):
        specification_values({specification("historical")})


def test_speech_budgets_fit_fifteen_minutes():
    import re
    from src.build_history_deck import SPEECH
    budgets = [int(m) * 60 + int(s) for m, s in re.findall(r"^## \d+\..*\((\d+):(\d\d)\)", SPEECH.read_text(), re.M)]
    assert len(budgets) == 14 and sum(budgets) <= 14 * 60 + 45
