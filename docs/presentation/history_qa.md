# Paper 8 · Q&A for the defense

Generated from the same results as the slides. **Q** is how the question may be asked, **A** is a short spoken answer (2–4 sentences), *Почему* is a note for the team in Russian.

## Mechanics

**Q1. Why does a smile mean excess kurtosis, and a slope mean skewness?**
A: Out-of-the-money options pay only in the tails. If both wings are priced above one volatility, the market puts more probability in both tails than a lognormal does: that is kurtosis. If one wing is lifted more, the distribution is asymmetric: that is skewness. Our example expiry has option-implied excess kurtosis {{us.smile.kurt_example}}.
*Почему:* Breeden–Litzenberger: вторая производная цены по страйку — риск-нейтральная плотность.

**Q2. If both make fat tails, how do stochastic volatility and jumps differ?**
A: By horizon. Jump kurtosis falls roughly as one over maturity, because independent jumps average out. Stochastic-volatility kurtosis builds up as variance has time to move. On bitcoin, with t-statistics clustered by date and expiry, {{history.u1.short_result}}. {{history.u1.long_result}} So below seven days, where the 1/T argument says jumps should matter most, SV is not worse. Only {{history.u1.wide}} strips pass the wide-strike rule and convexity affects the shortest maturities, so this profile is descriptive, not a test of jumps.
*Почему:* у iid-скачков кумулянты линейны по T, эксцесс ∝ 1/T. U1, слайд 10.

**Q3. What is the characteristic-function trick?**
A: For affine models the characteristic function of the log price has a closed form even when the density does not. The in-the-money probabilities are integrals of that function, and one function serves every strike. We reproduce all {{history.table1.n}} Table 1 prices within {{us.table1.maxdiff}} cents.
*Почему:* Heston (1993), Gil-Pelaez; формулы (8)–(13) статьи.

**Q4. What do the stars mean: λ* versus λ?**
A: Starred parameters are risk-neutral and price options; unstarred ones describe the actual process. They differ by risk premia: a jump premium raises λ* above λ, a variance premium lowers β* below β. So our option-implied intensity is not a forecast of how often bitcoin jumps.
*Почему:* формулы (3)–(5); β* = β − ξ.

## Data and design

**Q5. Why bitcoin and not a currency?**
A: Deribit publishes every option and futures trade with timestamps, across dozens of expiries, so we can redo Bates's design with transaction prices and test his maturity argument. We also return to the mark itself with BIS spot data and its euro equivalent (backup B8). Bitcoin is a third asset class, so we do not carry the result to index options.

**Q6. Deribit options are European; Bates's were American. Does it matter?**
A: It removes the early-exercise approximation from our side. Our pricing errors still include forward measurement, asynchronous trades and tick rounding. We reproduce Bates's European Fourier prices in Table 1 exactly. We did not implement his American approximation.

**Q7. What is the forward for each option trade?**
A: The Deribit index at the trade times the median futures basis for that expiry in the window. Three other forwards — nearest futures within five minutes, call–put parity and a cross-fitted IV forward — give Bates's order on the {{history.forward.common_trades}} trades they share; on its full panel the primary forward puts DVJD above SV. {{history.forward.own_ratio_sentence}} On the two-year control the joint SVC test gives LRs of {{r7fwd.lr.min}}–{{r7fwd.lr.max}} under every forward; a formal p-value exists only for the two large panels where the null refits converge, both {{control.r7.p}}, which rejects at 5% but not at our preregistered {{control.r7.threshold}} (B6c).
*Почему:* слайд 8 и B6.

**Q8. How do you know you read Deribit prices correctly?**
A: On the four dates with an archived native forward, our inversion matches Deribit's own implied volatility on {{iv.native.agreement}} of exact matches. The broader proxy checks fail mainly because the proxy forwards are out of sync, which is why we use the native check.
*Почему:* B3; поправка о конвенции зафиксирована до подгонки BTC.

**Q9. Why so few early Wednesdays?**
A: Free public history covers only parts of the archive before late 2024. {{history.archive}} Missing windows are labelled as unavailable, never as zero trades. The original two-year design is the historical panel without {{overlap.other}} sparse or edge Wednesdays. It shares {{overlap.weeks}} of {{overlap.total}} Wednesdays ({{overlap.share}} of trades) and gives the same model order and a ratio of {{history.control.ratio}} against {{us.sv.ratio}}, so the sparse early dates do not drive the ratio. It is not an independent sample, and its SV half-lives are shorter ({{control.sv.halflives}} against {{history.sv.halflives}} months).

## Estimation and tests

**Q10. Why least squares and not Bates's GLS?**
A: We fixed concentrated nonlinear least squares in advance and handle correlated errors by resampling whole weeks. Bates notes that his own OLS version made jumps economically insignificant. We refitted with his GLS and with IV weights: the option-to-series ratio stays between {{u3.ratio.min}} and {{u3.ratio.max}}, but the jump intensity moves from {{u3.lam.min}} to {{u3.lam.max}} a year across interior fits ({{u3.lam.bound_note}}). So the SV point ratio stays far above one under every estimator (no bootstrap for the alternatives), and the jump size does not, which is why we report jump presence only.

**Q11. What exactly is the time-series test?**
A: The weekly variance estimates from options should follow the square-root process with the same volatility of variance. We fit that process to the series and compare: options give {{us.sv.sigma_v_options}}, the series {{us.sv.sigma_v_series}}. A two-step Wald test with whole-week bootstrap errors gives z = {{history.wald.sigma_v.z}}, p {{history.wald.sigma_v.pr}} under the normal approximation. {{control.r7.sentence}}

**Q12. Why is the no-jump test on the boundary a problem, and what did you do?**
A: Zero intensity sits on the edge of the parameter space and jump sizes are unidentified there, so chi-square p-values are wrong. We simulated {{bound.repetitions}} option panels from the fitted no-jump model on the real BTC design and refitted both models each time: {{us.jump.null_summary}}. The bound is conditional: the server holding the frozen noise generator was released before the final reducer ran, so its final refit and the null-noise diagnostics could not be regenerated; no draw failed, and a better final free fit could only raise the observed LR.
*Почему:* Self–Liang (1987); бутстрап под нулём вместо χ².

**Q13. p below ten to the minus sixteen: is that believable?**
A: As a ranking of models, yes. As precision, no: tens of thousands of correlated trades and a misspecified model make standard errors too small. That is why we use whole-week bootstraps, simulations with known truth and one-week-ahead pricing. Our own Wald z of {{history.wald.sigma_v.z}} rejects clearly, but we quote its p only as below 0.001.

**Q14. Why don't you report the jump size for bitcoin?**
A: {{us.sims.SV.constrained_sentence}} That is in simulations with no jumps at all. With that failure we cannot trust a size estimate on real data, so we report only that jumps are present.

**Q15. If the time series does not see jumps, why believe them?**
A: Because two years of weekly returns are a weak test: with Bates-scale jumps and known variance, a fixed-mark weekly test detects them only {{history.power.104}} of the time at 104 weeks. At Bates's {{paper.t6.n}} weeks it is {{history.power.385}}, so his p = {{paper.t6.p_no_jumps}} is a real tension: it points to fewer physical jumps than option-implied (λ < λ*), or to power lost by estimating variance. We did not simulate power at bitcoin's scale, and our weekly fit gives option variance zero weight (cv1 = {{history.t6.cv1}}, against Bates's {{paper.t6.cv1}}), so the bitcoin test is in effect a constant-variance test; the option window overlaps the start of the weekly return, which would favour finding information, so the overlap cannot explain the zero weight. On bitcoin the no-jump test gives p ≤ {{history.t6.p}}; the evidence for jumps comes from options. Even after imposing the time-series restriction, adding jumps raises the joint likelihood by an LR of {{control.r9.lr}} (bootstrap p = {{control.r9.p}} on the two-year control).

## Results and interpretation

**Q16. Is the Plaza week really a jump?**
A: It was a large move after a scheduled G5 meeting. On BIS spot data for 1984–1991 our no-jump test gives bootstrap p = {{u5.spot.p_boot}}, and without that single week the LR is {{u5.spot.ex_lr}}. One scheduled event carries the whole jump evidence, which a constant-intensity model cannot represent.

**Q17. Your estimates differ from Bates's. Why?**
A: Different asset, period, contract type and estimator. Bitcoin variance is far higher. Its half-lives are imprecise and depend on the sample: {{history.sv.halflives}} months on the historical panel and {{control.sv.halflives}} on the two-year control, against his {{history.paper.halflives}}. The historical option β* of {{history.sv.beta_star}} has a bootstrap SE of {{history.sv.beta_star_se}}, so we do not claim a persistence difference. What reproduces is the direction: options need {{us.sv.ratio}} times the series volatility of variance, against his {{paper.sv.ratio_text}}.

**Q18. Why does SVJD price best but not hedge best?**
A: Next-week price RMSE is lowest for {{us.u2.best_price_model}}, but the lowest hedge dispersion is {{us.u2.best_hedge_model}}. Every delta hedge removes at least {{history.u2.hedge_cut}} of the unhedged risk; what remains includes jumps that a futures position cannot offset. The hedge SDs lie within {{history.u2.hedge_gap}} across {{history.u2.hedge_weeks}} correlated weeks, and the ranking is not tested. Bakshi, Cao and Chen found that the model that prices best is not the one that hedges best; here, no richer model improves the Black–Scholes futures delta.

**Q19. Parameters change across subsamples. Is the model useless?**
A: It is a one-factor model of a world with at least two variance factors; Bates says so himself. On our {{history.stab.k}} complete half-years equal volatility of variance is rejected ({{history.stab.sigma_v}}), and equal β* too ({{history.stab.beta}}). For pricing in a short window it is useful; as a stable description of the process it is not. That is our first next step.

**Q20. What would change your conclusion?**
A: A long enough return series to detect jumps directly, or an option panel where stochastic volatility alone passes the time-series test. A jump-size estimate that survives the known-truth recovery check would also let us say how large bitcoin's jumps are.

**Q21. Is there a variance risk premium in bitcoin options?**
A: Implied variance exceeds realized on average: the square root of mean DVOL variance is {{u6.implied_vol}} against {{u6.realized_vol}} for realized variance over the following week, positive in {{u6.positive}} of weeks. With {{u6.weeks}} weeks the t-statistic is only {{u6.t}} (p = {{u6.p}}), so we do not call it significant.
*Почему:* Carr–Wu (2009); премия в дисперсии = риск-нейтральное ожидание минус физическое. B9.

**Q22. Why is the SVJD β* at its bound, and does it matter?**
A: {{table2.bounds}}: under the pricing measure the free SVJD variance barely mean-reverts, so its half-life is not identified (B5a). The bound can only lower the SVJD fit, so the jump LR of the presence test is conservative, and the fitted-SV null refits use the same bounds. The U1 SVJD curves use this bounded fit.

**Q23. Why does half the bitcoin variance histogram sit in the top bin of Figure 3?**
A: The option-implied gamma uses α/β*, and β* is weakly identified (SE {{history.sv.beta_star_se}} against {{history.sv.beta_star}}), so the implied long-run variance α/β* = {{history.sv.longrun}} is {{history.sv.longrun_multiple}} times the mean fitted variance and the option curve piles up in the last bin. The headline test is on σv; the two-step Wald tests on α and β do not reject (p = {{history.wald.alpha.p}} and {{history.wald.beta.p}}).

## Code

**Q24. Did you use an existing implementation?**
A: No. The pricer, estimator, CIR likelihood, bootstraps and simulations are our own code. QuantLib and Monte Carlo appear only in tests.

**Q25. How do I reproduce the slides?**
A: From the repository, `python -m src.build_history_deck` rebuilds the slides, speech, Q&A and README table from the archived results. Refitting the market requires rebuilding the trade cache from the download registry on a server.
