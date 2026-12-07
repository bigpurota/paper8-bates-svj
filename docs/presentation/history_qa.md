# Paper 8 · Q&A for the defense

Generated from the same results as the slides. **Q** is how the question may be asked, **A** is a short spoken answer (2–4 sentences), *Почему* is a note for the team in Russian.

## Mechanics

**Q1. Why does a smile mean excess kurtosis, and a slope mean skewness?**
A: Out-of-the-money options pay only in the tails. If both wings are priced above one volatility, the market puts more probability in both tails than a lognormal does: that is kurtosis. If one wing is lifted more, the distribution is asymmetric: that is skewness. Our example expiry has option-implied excess kurtosis {{us.smile.kurt_example}}.
*Почему:* Breeden–Litzenberger: вторая производная цены по страйку — риск-нейтральная плотность.

**Q2. If both make fat tails, how do stochastic volatility and jumps differ?**
A: By horizon. Jump kurtosis falls roughly as one over maturity, because independent jumps average out. Stochastic-volatility kurtosis builds up as variance has time to move. On bitcoin, SVJD tracks the market kurtosis better from seven days on; at 0–2 days, SV is closer.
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
A: It removes the early-exercise approximation from our side, so our pricing error is pure model error. We reproduce Bates's European Fourier prices in Table 1 exactly. We did not implement his American approximation.

**Q7. What is the forward for each option trade?**
A: The Deribit index at the trade times the median futures basis for that expiry in the window. Three other forwards — nearest futures within five minutes, call–put parity and a cross-fitted IV forward — give the same model order on the {{history.forward.common_trades}} trades they share. On the two-year control the joint SVC test gives LRs of {{r7fwd.lr.min}}–{{r7fwd.lr.max}} under every forward, while no simulated null LR exceeds {{r7fwd.null.max}}; a formal p-value ({{control.r7.p}}) exists for the two large panels where the null refits converge (B6c).
*Почему:* слайд 8 и B6.

**Q8. How do you know you read Deribit prices correctly?**
A: On the four dates with an archived native forward, our inversion matches Deribit's own implied volatility on {{iv.native.agreement}} of exact matches. The broader proxy checks fail mainly because the proxy forwards are out of sync, which is why we use the native check.
*Почему:* B3; поправка о конвенции зафиксирована до подгонки BTC.

**Q9. Why so few early Wednesdays?**
A: Free public history covers only parts of the archive before late 2024. {{history.archive}} Missing windows are labelled as unavailable, never as zero trades. The original two-year design is shown as a separate control and gives the same conclusions.

## Estimation and tests

**Q10. Why least squares and not Bates's GLS?**
A: We fixed concentrated nonlinear least squares in advance and handle correlated errors by resampling whole weeks. Bates notes that his own OLS version made jumps economically insignificant. We refitted with his GLS and with IV weights: the option-to-series ratio stays between {{u3.ratio.min}} and {{u3.ratio.max}}, but the jump intensity moves from {{u3.lam.min}} to {{u3.lam.max}} a year. So the SV result is robust and the jump size is not, which is why we report jump presence only.

**Q11. What exactly is the time-series test?**
A: The weekly variance estimates from options should follow the square-root process with the same volatility of variance. We fit that process to the series and compare: options give {{us.sv.sigma_v_options}}, the series {{us.sv.sigma_v_series}}. A two-step Wald test with whole-week bootstrap errors gives p = {{history.wald.sigma_v.p}}. {{control.r7.sentence}}

**Q12. Why is the no-jump test on the boundary a problem, and what did you do?**
A: Zero intensity sits on the edge of the parameter space and jump sizes are unidentified there, so chi-square p-values are wrong. We simulated 200 option panels from the fitted no-jump model on the real BTC design and refitted both models each time: {{us.jump.null_summary}}.
*Почему:* Self–Liang (1987); бутстрап под нулём вместо χ².

**Q13. p below ten to the minus sixteen: is that believable?**
A: As a ranking of models, yes. As precision, no: tens of thousands of correlated trades and a misspecified model make standard errors too small. That is why we use whole-week bootstraps, simulations with known truth and one-week-ahead pricing.

**Q14. Why don't you report the jump size for bitcoin?**
A: In simulations with no jumps, the constrained model still found sizeable jumps in {{us.sims.SV.constrained_count}} of fits. With that failure we cannot trust a size estimate on real data, so we report only that jumps are present.

**Q15. If the time series does not see jumps, why believe them?**
A: Because it cannot see them even when they are there. With Bates-sized jumps, a weekly returns test has power {{history.power.104}} at 104 weeks and {{history.power.385}} at 385 weeks. On bitcoin the no-jump test gives p ≤ {{history.t6.p}}; the evidence for jumps comes from options. Even after imposing the time-series restriction, adding jumps raises the joint likelihood by an LR of {{control.r9.lr}} (bootstrap p = {{control.r9.p}} on the two-year control).

## Results and interpretation

**Q16. Is the Plaza week really a jump?**
A: It was an 8 percent move after a scheduled G5 meeting. On BIS spot data for 1984–1991 our no-jump test gives bootstrap p = {{u5.spot.p_boot}}, and without that single week the LR is {{u5.spot.ex_lr}}. One scheduled event carries the whole jump evidence, which a constant-intensity model cannot represent.

**Q17. Your estimates differ from Bates's. Why?**
A: Different asset, period, contract type and estimator. Bitcoin variance is far higher and more persistent: half-lives are {{history.sv.halflives}} months against his {{history.paper.halflives}}. What reproduces is the direction: options need {{us.sv.ratio}} times the series volatility of variance, against his {{paper.sv.ratio_text}}.

**Q18. Why does SVJD price best but not hedge best?**
A: Next-week price RMSE is lowest for {{us.u2.best_price_model}}, but the lowest hedge dispersion is {{us.u2.best_hedge_model}}. Every delta hedge removes at least {{history.u2.hedge_cut}} of the unhedged risk; what remains includes jumps that a futures position cannot offset. Bakshi, Cao and Chen report a similar gap on the S&P 500.

**Q19. Parameters change across subsamples. Is the model useless?**
A: It is a one-factor model of a world with at least two variance factors; Bates says so himself. For pricing in a short window it is useful; as a stable description of the process it is not. That is our first next step.

**Q20. What would change your conclusion?**
A: A long enough return series to detect jumps directly, or an option panel where stochastic volatility alone passes the time-series test. A jump-size estimate that survives the known-truth recovery check would also let us say how large bitcoin's jumps are.

**Q21. Is there a variance risk premium in bitcoin options?**
A: Implied variance exceeds realized on average: DVOL gives {{u6.implied_vol}} against {{u6.realized_vol}} realized over the following week, positive in {{u6.positive}} of weeks. With {{u6.weeks}} weeks the t-statistic is only {{u6.t}}, so we do not call it significant.
*Почему:* Carr–Wu (2009); премия в дисперсии = риск-нейтральное ожидание минус физическое. B9.

## Code

**Q22. Did you use an existing implementation?**
A: No. The pricer, estimator, CIR likelihood, bootstraps and simulations are our own code. QuantLib and Monte Carlo appear only in tests.

**Q23. How do I reproduce the slides?**
A: From the repository, `python -m src.build_history_deck` rebuilds the slides, speech, Q&A and README table from the archived results. Refitting the market requires rebuilding the trade cache from the download registry on a server.
