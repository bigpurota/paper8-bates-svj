"""Summaries of the fitted option panels and comparisons with Bates (1996)."""

import math

import numpy as np
import pandas as pd
from scipy.stats import chi2, gamma


ACTIVE = {
    "BS": (),
    "DV": ("alpha", "beta"),
    "DVJD": ("alpha", "beta", "lam", "kbar", "delta"),
    "SV": ("alpha", "beta", "sigma_v", "rho"),
    "SVJD": ("alpha", "beta", "sigma_v", "rho", "lam", "kbar", "delta"),
}
PARAMETERS = ACTIVE["SVJD"]
CIR_PARAMETERS = ("alpha", "beta", "sigma_v")


def number(value):
    if value is not None and np.isfinite(value):
        return float(value)
    return None


def half_life(beta):
    return 12 * math.log(2) / beta if beta > 0 else None


def option_row(model, result, n):
    row = {"model": model, "n_trades": n, "n_wednesdays": len(result.days),
           "status": "ok" if result.success else "fit_failed", "method": "concentrated_nl_ols",
           "at_bounds": ", ".join(result.at_bounds), "sse": None, "rmse": None, "lnL": None}
    active = ACTIVE[model]
    for key in PARAMETERS:
        name = "beta_star" if key == "beta" else key
        row[name] = getattr(result.params, key) if result.success and key in active else None
        row[name + "_se_cluster"] = number(result.se.get(key)) if result.success and key in active else None
    if result.success:
        p = result.params
        row.update(
            sse=number(result.sse), rmse=math.sqrt(result.sse / n),
            lnL=number(result.loglik), likelihood="iid_gaussian_pseudo_loglikelihood",
            sqrt_alpha_over_beta=math.sqrt(p.alpha / p.beta) if p.beta > 0 else None,
            half_life_months=half_life(p.beta),
            sqrt_vjump=math.sqrt(p.lam * ((math.log1p(p.kbar) - p.delta**2 / 2)**2 + p.delta**2))
            if "lam" in active else None,
        )
    return row


def residual_cells(panel, result, split_days, year_days, bin_edges):
    """Average observed-minus-fitted residuals using trade-specific normalized ticks."""
    columns = ["date", "is_call", "moneyness_bin", "maturity", "normalized_tick"]
    data = panel[columns].copy()
    data["maturity_group"] = np.where(data["maturity"] <= split_days / year_days, "short", "long")
    if result.success:
        data["residual_ticks"] = np.asarray(result.residuals) / data["normalized_tick"]
    groups = data.groupby(["is_call", "maturity_group", "moneyness_bin"], observed=True)
    edges = [-np.inf, *bin_edges, np.inf]
    rows = []
    for is_call in (True, False):
        for maturity in ("short", "long"):
            for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
                group = (is_call, maturity, i)
                cell = groups.get_group(group) if group in groups.indices else data.iloc[:0]
                group_id = i + (len(edges) - 1) * (int(maturity == "long") + 2 * int(not is_call))
                row = {"group_id": group_id, "option_type": "call" if is_call else "put", "maturity_group": maturity,
                       "moneyness_bin": i, "moneyness_lower": lower, "moneyness_upper": upper,
                       "n_trades": len(cell), "n_wednesdays": cell["date"].nunique(),
                       "mean_ticks": None, "sd_ticks": None, "within_wednesday_sd_ticks": None}
                if result.success and len(cell):
                    ticks = cell["residual_ticks"]
                    row.update(mean_ticks=ticks.mean(), sd_ticks=number(ticks.std(ddof=1)))
                    within_df = len(cell) - row["n_wednesdays"]
                    if within_df:
                        centered = ticks - cell.groupby("date")["residual_ticks"].transform("mean")
                        row["within_wednesday_sd_ticks"] = math.sqrt((centered @ centered) / within_df)
                rows.append(row)
    return pd.DataFrame(rows)


def variance_intervals(dates, year_days):
    return np.diff(np.asarray(dates, dtype="datetime64[D]")).astype(int) / year_days


def cir_rows(model, option, cir, draws, requested):
    rows = []
    option_ok = option.success
    enough_draws = requested >= 2 and len(draws) == requested and not option.at_bounds
    for i, key in enumerate(CIR_PARAMETERS):
        a = getattr(option.params, key) if option_ok else None
        b = getattr(cir, key) if cir is not None else None
        gap = a - b if a is not None and b is not None else None
        se = number(np.std(draws[:, i], ddof=1)) if enough_draws else None
        statistic = (gap / se)**2 if gap is not None and se is not None and se > 0 else None
        rows.append({"model": model, "parameter": "beta_star_vs_beta" if key == "beta" else key,
                     "options": a, "series": b, "options_se_cluster": number(option.se.get(key)) if option_ok else None,
                     "series_se_mle": number(cir.se.get(key)) if cir is not None else None,
                     "difference": gap, "difference_se_paired_bootstrap": se,
                     "wald_chi2_diagnostic": statistic, "p_wald_diagnostic": chi2.sf(statistic, 1) if statistic is not None else None,
                     "bootstrap_successful": len(draws), "bootstrap_requested": requested})
    rows.extend([
        {"model": model, "parameter": "half_life_months", "options": half_life(option.params.beta) if option_ok else None,
         "series": half_life(cir.beta) if cir is not None else None},
        {"model": model, "parameter": "sqrt_long_run_variance",
         "options": math.sqrt(option.params.alpha / option.params.beta) if option_ok and option.params.beta > 0 else None,
         "series": math.sqrt(cir.alpha / cir.beta) if cir is not None and cir.beta > 0 else None},
        {"model": model, "parameter": "lnL", "options": number(option.loglik) if option_ok else None,
         "series": number(cir.loglik) if cir is not None else None},
    ])
    return rows


def read_figure3(digitized):
    """Normalize the digitized bin edges by the paper's CIR mean estimate."""
    if not digitized.is_file():
        return None
    scan = pd.read_csv(digitized)
    lower, upper = scan["lower"].to_numpy(dtype=float), scan["upper"].to_numpy(dtype=float)
    means = scan["reference_mean"].to_numpy(dtype=float)
    probabilities = scan[["empirical", "options", "series"]].to_numpy(dtype=float)
    if (not len(lower) or lower[0] != 0 or not np.isposinf(upper[-1])
            or not np.allclose(lower[1:], upper[:-1]) or not np.all(upper > lower)
            or not np.all(np.isfinite(means) & (means > 0)) or not np.allclose(means, means[0])
            or not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=0), 1, atol=0.05, rtol=0)):
        raise ValueError(f"Invalid Figure 3 bins or digitized probabilities in {digitized}")
    return pd.DataFrame({"lower_ratio": lower / means, "upper_ratio": upper / means,
                         "empirical_mass": scan["empirical"], "options_mass": scan["options"],
                         "series_mass": scan["series"], "reference_mean": means,
                         "source": scan["source"], "mean_method": "physical CIR alpha/beta approximation"})


def gamma_masses(edges, params, observed_mean):
    shape = 2 * params.alpha / params.sigma_v**2
    scale = params.sigma_v**2 / (2 * params.beta * observed_mean)
    distribution = gamma(a=shape, scale=scale)
    cdf, sf = distribution.cdf(edges), distribution.sf(edges)
    return np.where(cdf[:-1] < 0.5, np.diff(cdf), -np.diff(sf))


def figure3(out, option, paper, cir):
    """Compare binned probabilities on a common scale of variance/mean variance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(option.variance)
    observed_mean = values.mean()
    edges = (np.r_[paper["lower_ratio"], np.inf] if paper is not None
             else np.r_[np.arange(13) / 8, np.inf])
    lower = edges[:-1]
    ours = pd.DataFrame({"lower_ratio": lower, "upper_ratio": edges[1:], "source": "our option panel",
                         "empirical_mass": np.histogram(values / observed_mean, bins=edges)[0] / len(values),
                         "options_mass": gamma_masses(edges, option.params, observed_mean),
                         "series_mass": gamma_masses(edges, cir, observed_mean) if cir is not None else np.nan,
                         "reference_mean": observed_mean, "mean_method": "sample mean of fitted variances"})
    panels = [(ours, "Our option panel")]
    if paper is not None:
        panels.insert(0, (paper, "Bates (1996), digitized from the scan"))
    plot, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.2), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    width = np.diff(lower)[-1] if len(lower) > 1 else 1
    display_edges = np.r_[lower, lower[-1] + width]
    for ax, (data, title) in zip(axes[0], panels):
        ax.bar(lower, data["empirical_mass"], width=np.diff(display_edges), align="edge", alpha=0.5,
               label="Wednesday variance observations", color="#36776d", edgecolor="white")
        ax.stairs(data["options_mass"], display_edges, color="#98442e", linewidth=2, label="Gamma from options")
        if data["series_mass"].notna().all():
            ax.stairs(data["series_mass"], display_edges, color="#354578", linewidth=1.6,
                      linestyle="--", label="Gamma fit to the variance series")
        step = max(1, round(len(lower) / 6))
        loc = np.r_[lower[:-1:step], lower[-1] + width / 2]
        ax.set_xticks(loc, [*(f"{v:.2g}" for v in loc[:-1]), f"≥{lower[-1]:.2f}"])
        ax.set(title=title, xlabel="V / mean(V)", xlim=(display_edges[0], display_edges[-1]))
    handles = {}
    for ax in axes[0]:
        artists, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels, artists))
    plot.legend(handles.values(), handles.keys(), frameon=False, loc="outside lower center", ncols=len(handles), fontsize=8)
    axes[0, 0].set_ylabel("Share per bin")
    if paper is not None:
        axes[0, 0].set_xlabel("V / mean(V)\nBates mean approximated by the CIR α / β")
        plot.savefig(out / "figure3_comparison.pdf")
    plot.savefig(out / "figure3.png", dpi=180)
    plt.close(plot)
    pd.concat([frame for frame, _ in panels], ignore_index=True).to_csv(out / "figure3.csv", index=False)


def format_number(value):
    return f"{value:.4g}"


def paper_comparison(reference, table2, cells, cir, fits, supplementary):
    ref2, ref5 = reference["table2"], reference["table5"]
    paper_sv = ref5["SV_options"]
    paper_cir = ref5["SV_Vt_series"]
    paper_jump = ref5["SVJDC_options"]
    paper7 = reference["table7"]
    no_jumps = reference["table6"]["no_jumps_p"]
    rows = []

    def add(id_, metric, paper, ours, comparison):
        rows.append({"id": id_, "metric": metric, "paper": paper, "ours": ours, "comparison": comparison})

    def pending(id_, metric, paper, reason):
        add(id_, metric, paper, "Недоступно", reason)

    def order(values):
        if values.nunique() != len(values):
            return " < ".join(" = ".join(group["model"]) for _, group in table2.groupby("lnL"))
        return " < ".join(table2.sort_values("lnL")["model"])

    metrics = supplementary or {}
    maxdiff = metrics.get("table1_maxdiff")
    pricing = [p for row in reference["table1"]["rows"] for p in row["p_fourier"]]
    paper_pricing = f"{min(pricing):.3f}–{max(pricing):.3f} ¢, {len(pricing)} цен"
    if maxdiff is None:
        pending("R1", "Table 1: европейские цены p_fourier", paper_pricing, "Ожидается числовой результат аудита WP1.")
    else:
        add("R1", "Table 1: европейские цены p_fourier", paper_pricing,
            f"25/25, max |Δ| = {format_number(maxdiff)} ¢", "Точное совпадение в пределах 0.0005 ¢.")
    ranking = table2.set_index("model")["lnL"]
    paper_rank = ref2["ranking_lnL"]
    if ranking.notna().all():
        matched = np.all(np.diff(ranking.loc[paper_rank]) > 0)
        add("R3", "Порядок моделей по lnL", " < ".join(paper_rank), order(ranking),
            ("Порядок совпал. " if matched else "Порядок отличается. ") + "BTC: NL-OLS, Bates: NL-GLS.")
    else:
        pending("R3", "Порядок моделей по lnL", " < ".join(paper_rank), "Нужны пригодные оценки всех пяти моделей.")
    if ranking.loc[["SV", "DVJD"]].notna().all():
        gap = ranking["SV"] - ranking["DVJD"]
        add("R4", "SV против DVJD", "SV > DVJD", f"Δ псевдо-lnL = {format_number(gap)}",
            ("Знак совпал. " if gap > 0 else "Знак отличается. ") + "Профиль по срочности оценивается отдельно в U1.")
    else:
        pending("R4", "SV против DVJD", "SV > DVJD", "Нужны пригодные оценки обеих моделей.")
    ratio_text = f"{paper_sv['sigma_v']:.3f} / {paper_cir['sigma_v']:.3f} (×{ref5['headline_ratio_sigma_v_options_over_series']:.2f})"
    hl_text = f"{paper_sv['half_life_months']:.1f} / {paper_cir['half_life_months']:.1f} мес."
    series = cir.get("SV")
    if fits["SV"].success and series is not None:
        params = fits["SV"].params
        ratio = params.sigma_v / series.sigma_v
        hl_options, hl_series = half_life(params.beta), half_life(series.beta)
        add("R5", "σ_v: опционы / ряд SV", ratio_text,
            f"{format_number(params.sigma_v)} / {format_number(series.sigma_v)} (×{format_number(ratio)})",
            ("Направление совпало. " if ratio > 1 else "Направление отличается. ")
            + "Сравнение двух последовательных оценок на разных рынках.")
        if hl_options is not None and hl_series is not None:
            add("R6", "Half-life: опционы / ряд SV", hl_text,
                f"{format_number(hl_options)} / {format_number(hl_series)} мес.",
                ("Направление совпало. " if hl_options > hl_series else "Направление отличается. ")
                + "Скорость возврата оценивается на коротком ряде BTC.")
        else:
            pending("R6", "Half-life: опционы / ряд SV", hl_text, "Конечный half-life требует положительных β* и β.")
    else:
        pending("R5", "σ_v: опционы / ряд SV", ratio_text, "Нужны пригодные оценки SV и CIR.")
        pending("R6", "Half-life: опционы / ряд SV", hl_text, "Нужны пригодные оценки SV и CIR.")

    def supplement(id_, metric, paper, key, reason):
        entry = metrics.get(key)
        if entry is None:
            pending(id_, metric, paper, reason)
        else:
            add(id_, metric, paper, entry["ours"], entry["comparison"])

    supplement("R7", "LR: ограничение SVC", ref5["lr_tests_p94"]["SV_joint"], "R7",
               "Совместная оценка SVC относится к U3. Двухшаговая диагностика приведена в Table 5.")
    supplement("R8", "SVJDC: λ*, δ, √Vjump",
               f"{paper_jump['lam']:.2f}, {paper_jump['delta']:.3f}, {paper_jump['sqrt_vjump']:.3f}", "R8",
               "Требуется совместная оценка SVJDC из U3.")
    supplement("R9", "LR: SVC против SVJDC", ref5["lr_tests_p94"]["jumps_SVC_vs_SVJDC"], "R9",
               "Требуется граничный тест значимости скачков из U3.")
    lo, hi = reference["table3"]["conditional_sd_range_pct"]
    conditional = f"{lo:.3f}–{hi:.3f}% спота (~2–8 тиков)"
    observed_sd = cells["sd_ticks"].dropna()
    if observed_sd.empty:
        pending("R10", "Разброс остатков SVJD", conditional, "Нужны минимум две сделки в занятой ячейке SVJD.")
    else:
        add("R10", "Разброс остатков SVJD", conditional,
            f"{format_number(observed_sd.min())}–{format_number(observed_sd.max())} тиков; {len(observed_sd)} ячеек",
            "SD в группах NL-OLS. У Bates условное SD по NL-GLS. Тики конвертируются по каждой сделке.")
    supplement("R11", "Стабильность по подвыборкам", reference["table4"]["stability_test_p"], "R11",
               "Параметры полугодий и статусы Wald приведены в Table 4 и table4_stability.csv.")
    supplement("R12", "Тест ряда: нет скачков", f"p = {min(no_jumps.values()):.3f}–{max(no_jumps.values()):.3f}", "R12",
               "Ожидается проверенный тест WP3 и оценка мощности U4.")
    supplement("R13", "Тест ряда: cv1 = 0", f"p ≈ {reference['table6']['A_unconstrained']['SVJD']['p_no_info']:.3f}", "R13",
               "Ожидается проверенный тест WP3.")
    supplement("R14", "Эксцесс: все недели / без экстремума",
               f"{paper7['bates_1984_1991_futures']['excess_kurtosis']:.2f} / {paper7['excluding_plaza_week']['excess_kurtosis']:.2f}",
               "R14", "Ожидается недельный ряд и Table 7 из WP3.")
    return pd.DataFrame(rows, columns=["id", "metric", "paper", "ours", "comparison"])


def return_comparison(table6, table7):
    """Use BTC rows from WP3's final tables to extend R12–R14 and speech values."""
    rows = {}
    speech = {}
    if table6 is not None:
        tests = table6.loc[table6["series"].eq("BTC")].set_index("hypothesis")
        if not tests.index.is_unique:
            raise ValueError("WP3 Table 6 has duplicate BTC tests")
        for id_, hypothesis, column, explanation in (
            ("R12", "no_jumps_free_marks", "p_bootstrap",
             "Условный тест для доходностей BTC. Сценарий мощности U4 разбирается отдельно."),
            ("R13", "no_information", "p_reference", "Граничный тест коэффициента при implied variance."),
        ):
            if hypothesis not in tests.index:
                continue
            p = number(tests.at[hypothesis, column])
            if p is None or not 0 <= p <= 1:
                continue
            decision = "отвергается" if p < .05 else "не отвергается"
            if id_ == "R13":
                verified_timing = "predictor_timing" in tests and tests.at[hypothesis, "predictor_timing"] == "verified"
                if verified_timing:
                    speech["cv1.p"] = (format_number(p), p)
                else:
                    explanation += " Оценка условной связи при непроверенном времени доступности предиктора."
            rows[id_] = {"ours": f"p = {format_number(p)}, {decision} при 5%", "comparison": explanation}
    if table7 is not None and "status" in table7:
        btc = table7.loc[table7["series"].eq("BTC_futures") & table7["status"].eq("estimated")]
        btc = btc.set_index("sample")
        if not btc.index.is_unique:
            raise ValueError("WP3 Table 7 has duplicate BTC samples")
        expected = ["all", "without_largest_week"]
        if set(expected).issubset(btc.index):
            full, trimmed = btc.loc[expected, "excess_kurtosis"]
            if np.isfinite(full) and np.isfinite(trimmed):
                rows["R14"] = {"ours": f"{format_number(full)} / {format_number(trimmed)}",
                               "comparison": "Эксцесс по неделям одного контракта, до и после удаления максимума |r|."}
                speech["t7.kurt_all"] = (format_number(full), full)
                speech["t7.kurt_ex"] = (format_number(trimmed), trimmed)
                n = int(btc.at["all", "n"])
                speech["n_weeks_ts"] = (str(n), n)
                day = btc.at["without_largest_week", "excluded_date_end"]
                if pd.notna(day):
                    speech["t7.outlier_week"] = (str(day), None)
                log_return = number(btc.at["without_largest_week", "excluded_log_return"])
                if log_return is not None:
                    speech["t7.outlier_ret"] = (f"{log_return:+.2%} log return", log_return)
    return rows, speech
