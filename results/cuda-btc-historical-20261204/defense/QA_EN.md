# Paper 8 · Q&A for the defense

Generated from the same results as the slides. **Q** is how the question may be asked, **A** is a short spoken answer (2–4 sentences), *Почему* is a note for the team in Russian.

## Mechanics

**Q1. Why does a smile mean excess kurtosis, and a slope mean skewness?**
A: Out-of-the-money options pay only in the tails. If both wings are priced above one volatility, the market puts more probability in both tails than a lognormal does: that is kurtosis. If one wing is lifted more, the distribution is asymmetric: that is skewness. Our example expiry has option-implied excess kurtosis 1.88.
*Почему:* Breeden–Litzenberger: вторая производная цены по страйку — риск-нейтральная плотность.

**Q2. If both make fat tails, how do stochastic volatility and jumps differ?**
A: By horizon. Jump kurtosis falls roughly as one over maturity, because independent jumps average out. Stochastic-volatility kurtosis builds up as variance has time to move. On bitcoin, with t-statistics clustered by date and expiry, SV is closer at 2–7 days (|t| = 4.2). SVJD is closer at 7–30 and 30–90 days (t = 15.8, 2.8). No significant difference at 0–2, 90–183 and 183–365 days (|t| ≤ 1.4). So below seven days, where the 1/T argument says jumps should matter most, SV is not worse. Only 6 strips pass the wide-strike rule and convexity affects the shortest maturities, so this profile is descriptive, not a test of jumps.
*Почему:* у iid-скачков кумулянты линейны по T, эксцесс ∝ 1/T. U1, слайд 10.

**Q3. What is the characteristic-function trick?**
A: For affine models the characteristic function of the log price has a closed form even when the density does not. The in-the-money probabilities are integrals of that function, and one function serves every strike. We reproduce all 25 Table 1 prices within 0.000496 cents.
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
A: The Deribit index at the trade times the median futures basis for that expiry in the window. Three other forwards — nearest futures within five minutes, call–put parity and a cross-fitted IV forward — give Bates's order on the 2,420 trades they share; on its full panel the primary forward puts DVJD above SV. On each forward's own support the option-to-series ratio is 3.19, 3.21 and 2.78 for the index × basis, nearest futures and call–put parity forwards, but only 1.17 for the cross-fitted IV forward, whose 33,709 trades span 211 Wednesdays. Its options give a volatility of variance of 1.49, close to the primary 1.37, while its weekly series gives 1.27 against 0.43; so the drop comes with the wider sample, not with the forward alone. On the two-year control the joint SVC test gives LRs of 81.6–158.9 under every forward; a formal p-value exists only for the two large panels where the null refits converge, both 0.040, which rejects at 5% but not at our preregistered 1% (B6c).
*Почему:* слайд 8 и B6.

**Q8. How do you know you read Deribit prices correctly?**
A: On the four dates with an archived native forward, our inversion matches Deribit's own implied volatility on 100.00% (905/905) of exact matches. The broader proxy checks fail mainly because the proxy forwards are out of sync, which is why we use the native check.
*Почему:* B3; поправка о конвенции зафиксирована до подгонки BTC.

**Q9. Why so few early Wednesdays?**
A: Free public history covers only parts of the archive before late 2024. 1,243/4,184 scheduled windows archived. 2,941 documented unavailable. Missing windows are labelled as unavailable, never as zero trades. The original two-year design is the historical panel without 13 sparse or edge Wednesdays. It shares 104 of 117 Wednesdays (94.5% of trades) and gives the same model order and a ratio of 3.27 against 3.19, so the sparse early dates do not drive the ratio. It is not an independent sample, and its SV half-lives are shorter (8.63 and 1.91 against 20.04 and 10.10 months).

## Estimation and tests

**Q10. Why least squares and not Bates's GLS?**
A: We fixed concentrated nonlinear least squares in advance and handle correlated errors by resampling whole weeks. Bates notes that his own OLS version made jumps economically insignificant. We refitted with his GLS and with IV weights: the option-to-series ratio stays between 2.55 and 3.27, but the jump intensity moves from 4.5 to 20.5 a year across interior fits (IV-weighted NL-OLS reaches 33 with σv at its bound). So the SV point ratio stays far above one under every estimator (no bootstrap for the alternatives), and the jump size does not, which is why we report jump presence only.

**Q11. What exactly is the time-series test?**
A: The weekly variance estimates from options should follow the square-root process with the same volatility of variance. We fit that process to the series and compare: options give 1.374, the series 0.4308. A two-step Wald test with whole-week bootstrap errors gives z = 9.7, p < 0.001 under the normal approximation. On the reproduced two-year control, Bates's joint SVC restriction gives LR 157.3; 0 of 192 converged draws simulated under SVC reach it, and the 7 non-converged draws count against the null, so bootstrap p = 0.040. That rejects at 5% but not at our preregistered 1% criterion for the joint test. With 7 failed draws counted against the null, 8/200 = 0.040 is the smallest p this run could give.

**Q12. Why is the no-jump test on the boundary a problem, and what did you do?**
A: Zero intensity sits on the edge of the parameter space and jump sizes are unidentified there, so chi-square p-values are wrong. We simulated 200 option panels from the fitted no-jump model on the real BTC design and refitted both models each time: 1 of 200 null LRs reach the observed 5,840, conditional p ≤ 2/201. The bound is conditional: the server holding the frozen noise generator was released before the final reducer ran, so its final refit and the null-noise diagnostics could not be regenerated; no draw failed, and a better final free fit could only raise the observed LR.
*Почему:* Self–Liang (1987); бутстрап под нулём вместо χ².

**Q13. p below ten to the minus sixteen: is that believable?**
A: As a ranking of models, yes. As precision, no: tens of thousands of correlated trades and a misspecified model make standard errors too small. That is why we use whole-week bootstraps, simulations with known truth and one-week-ahead pricing. Our own Wald z of 9.7 rejects clearly, but we quote its p only as below 0.001.

**Q14. Why don't you report the jump size for bitcoin?**
A: The constrained model exceeded the 0.03 cutoff for the square root of jump variance in 72 of 98 fits, or 73.5%, against the allowed 20%. That is in simulations with no jumps at all. With that failure we cannot trust a size estimate on real data, so we report only that jumps are present.

**Q15. If the time series does not see jumps, why believe them?**
A: Because two years of weekly returns are a weak test: with Bates-scale jumps and known variance, a fixed-mark weekly test detects them only 54.4% of the time at 104 weeks. At Bates's 385 weeks it is 90.4%, so his p = 0.117 is a real tension: it points to fewer physical jumps than option-implied (λ < λ*), or to power lost by estimating variance. We did not simulate power at bitcoin's scale, and our weekly fit gives option variance zero weight (cv1 = 0, against Bates's 0.61), so the bitcoin test is in effect a constant-variance test; the option window overlaps the start of the weekly return, which would favour finding information, so the overlap cannot explain the zero weight. On bitcoin the no-jump test gives p ≤ 0.31; the evidence for jumps comes from options. Even after imposing the time-series restriction, adding jumps raises the joint likelihood by an LR of 5,047 (bootstrap p = 0.020 on the two-year control).

## Results and interpretation

**Q16. Is the Plaza week really a jump?**
A: It was a large move after a scheduled G5 meeting. On BIS spot data for 1984–1991 our no-jump test gives bootstrap p = 0.020, and without that single week the LR is 0.00. One scheduled event carries the whole jump evidence, which a constant-intensity model cannot represent.

**Q17. Your estimates differ from Bates's. Why?**
A: Different asset, period, contract type and estimator. Bitcoin variance is far higher. Its half-lives are imprecise and depend on the sample: 20.04 and 10.10 months on the historical panel and 8.63 and 1.91 on the two-year control, against his 6.4 and 2.3. The historical option β* of 0.415 has a bootstrap SE of 0.404, so we do not claim a persistence difference. What reproduces is the direction: options need 3.19 times the series volatility of variance, against his 2.04.

**Q18. Why does SVJD price best but not hedge best?**
A: Next-week price RMSE is lowest for SVJD, but the lowest hedge dispersion is BS. Every delta hedge removes at least 63.9% of the unhedged risk; what remains includes jumps that a futures position cannot offset. The hedge SDs lie within 5% across 102 correlated weeks, and the ranking is not tested. Bakshi, Cao and Chen found that the model that prices best is not the one that hedges best; here, no richer model improves the Black–Scholes futures delta.

**Q19. Parameters change across subsamples. Is the model useless?**
A: It is a one-factor model of a world with at least two variance factors; Bates says so himself. On our 4 complete half-years equal volatility of variance is rejected (χ²(3) = 13.3, p = 0.004), and equal β* too (χ²(3) = 28.8, p < 0.001). For pricing in a short window it is useful; as a stable description of the process it is not. That is our first next step.

**Q20. What would change your conclusion?**
A: A long enough return series to detect jumps directly, or an option panel where stochastic volatility alone passes the time-series test. A jump-size estimate that survives the known-truth recovery check would also let us say how large bitcoin's jumps are.

**Q21. Is there a variance risk premium in bitcoin options?**
A: Implied variance exceeds realized on average: the square root of mean DVOL variance is 45.8% against 41.9% for realized variance over the following week, positive in 78% of weeks. With 104 weeks the t-statistic is only 1.05 (p = 0.29), so we do not call it significant.
*Почему:* Carr–Wu (2009); премия в дисперсии = риск-нейтральное ожидание минус физическое. B9.

**Q22. Why is the SVJD β* at its bound, and does it matter?**
A: SVJD β* = 0.001 at its bound: under the pricing measure the free SVJD variance barely mean-reverts, so its half-life is not identified (B5a). The bound can only lower the SVJD fit, so the jump LR of the presence test is conservative, and the fitted-SV null refits use the same bounds. The U1 SVJD curves use this bounded fit.

**Q23. Why does half the bitcoin variance histogram sit in the top bin of Figure 3?**
A: The option-implied gamma uses α/β*, and β* is weakly identified (SE 0.404 against 0.415), so the implied long-run variance α/β* = 1.05 is 4.7 times the mean fitted variance and the option curve piles up in the last bin. The headline test is on σv; the two-step Wald tests on α and β do not reject (p = 0.494 and 0.840).

## Code

**Q24. Did you use an existing implementation?**
A: No. The pricer, estimator, CIR likelihood, bootstraps and simulations are our own code. QuantLib and Monte Carlo appear only in tests.

**Q25. How do I reproduce the slides?**
A: From the repository, `python -m src.build_history_deck` rebuilds the slides, speech, Q&A and README table from the archived results. Refitting the market requires rebuilding the trade cache from the download registry on a server.
