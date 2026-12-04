# Paper 8 · вопросы к защите и ответы

Формат: **Q** — вопрос, как его зададут (EN). **A** — короткий ответ вслух (EN, 2–4 фразы). *Почему* — объяснение по-русски для себя. `{{key}}` — наши числа (подставляет `build_docs.py`).

---

## Механика

**Q1. Why does a smile mean excess kurtosis, and a slope mean skewness?**
A: Out-of-the-money options pay only in the tails. If both wings are priced above one sigma, the market puts more probability in both tails than a lognormal does: that is kurtosis. If only one wing is lifted, the distribution is asymmetric: that is skewness.
*Почему:* Breeden–Litzenberger: вторая производная цены по страйку = риск-нейтральная плотность. Дорогие крылья = толстые хвосты.

**Q2. How do stochastic volatility and jumps differ, if both make fat tails?**
A: By horizon. With stochastic volatility, kurtosis builds up as volatility has time to wander, so it grows with maturity at short horizons. Jumps are independent shocks, so their kurtosis is diluted by the central limit theorem, roughly as one over maturity.
*Почему:* У iid-скачков кумулянты растут линейно по T, поэтому эксцесс = κ4/κ2² ∝ 1/T. У SV эффект накапливается через дисперсию дисперсии.

**Q3. What is the characteristic function trick?**
A: For affine models the characteristic function of the log price has a closed form, even when the density does not. The probability that the option ends in the money is an integral of that function. One function serves every strike, which makes pricing fast.
*Почему:* Heston (1993), Gil-Pelaez. В статье это формулы (8)–(13).

**Q4. What do the stars mean — λ* versus λ?**
A: Starred parameters are risk-neutral: they price options. Unstarred ones describe the actual process. They differ by risk premia: a jump premium makes λ* higher than λ, a volatility premium makes β* lower than β.
*Почему:* Формулы (3)–(5). У Bates β* = β − ξ.

**Q5. Why is the volatility risk premium assumed proportional to V?**
A: It keeps the risk-neutral variance process in the same square-root family, so the closed form survives. It must also vanish at V = 0, which rules out other forms. Bates says it is an approximation under general preferences.
*Почему:* Сноски 8–9, формула (4).

## Данные и дизайн

**Q6. Why bitcoin, not a currency?**
A: Deribit gives us timestamped option and futures trades on the same exchange. We use transaction prices to test which models fit the bitcoin smile. A historical ticker provides an independent forward on four Wednesdays. The return analysis also covers the Deutsche mark and its euro equivalent.
*Почему:* `docs/data_sources.md`. MOEX Si — кандидат, но доступ не проверен.

**Q7. Deribit options are European; Bates’ were American. Does it matter?**
A: It makes our job easier: no early-exercise approximation is needed. We still implemented Bates’ approximation to reproduce Table 1, where the error against finite differences is about one tick, as in the paper.

**Q8. Why Wednesdays and a three-hour window?**
A: To mirror Bates: weekly sampling, and the hours when both the US and Europe trade. The window 14:00–17:00 UTC is his 9:00–12:00 in New York. We fixed it before looking at the data; another window is a robustness check.

**Q9. What is the underlying price for each option trade?**
A: The forward of the same expiry: the index price at the moment of the trade times the futures basis for that expiry in the window. Bates used the nearest futures trade within five minutes; we report that as a robustness check.

**Q10. How do you know you read Deribit prices correctly?**
A: We recover Deribit’s own implied volatility from the traded price with our Black–Scholes inversion: {{us.iv_check.share}} of trades match within 0.05 volatility points.

## Оценка и тесты

**Q11. Why generalized least squares, not ordinary?**
A: Errors are correlated: options of similar strike and maturity move together, and the model is misspecified. OLS also overweights the heavily traded at-the-money options. Bates notes that his earlier OLS version found economically insignificant jumps. We show how our estimates change between the two in a backup slide.
*Почему:* Сноска 17; наш U3.

**Q12. What exactly is the time-series test?**
A: The variance series estimated from options should follow the square-root process with the same α and σ_v. Its transition density is noncentral chi-squared, so we can write its likelihood and test the restriction with a likelihood ratio.

**Q13. Why is the no-jump test on the boundary a problem?**
A: Zero intensity lies on the boundary. When intensity is zero, the data cannot identify the distribution of jump sizes. For BTC we simulate from the fitted no-jump model on the observed Wednesday design, refit both models to every simulated panel, and compare the market LR with that distribution.
*Почему:* Self–Liang (1987); chi-bar-squared.

**Q14. p below ten to the minus sixteen — is that believable?**
A: As a ranking of models, yes. As a measure of precision, no: twenty thousand correlated trades and a misspecified model make standard errors too small. That is why we add simulations and out-of-sample checks.

**Q15. If the time series does not see jumps, why believe them?**
A: The returns test detected jumps in {{us.power.T385}} of simulated 385-week histories under our specified alternative. For the market evidence, we report the separate options test. Giving a number for jump size also requires the constrained model to recover known sizes in simulation.

## Результаты и интерпретация

**Q16. Is the Plaza jump really a jump?**
A: It was an 8 percent move in one week after a scheduled G5 meeting. In a model with constant jump intensity it looks like a jump, but it was a known date. That is a limitation of a model with a constant λ.

**Q17. Your estimates differ from Bates’. Why?**
A: Different asset, period and sample size: bitcoin volatility is about four times the mark’s, so compare jumps in units of volatility and pricing errors in ticks. We match signs, the ranking of models and the direction of the key test: {{us.match_summary}}.

**Q18. Why does the jump model price better but not hedge better?**
A: The jump is a discontinuity: no delta position in the underlying covers it. A model that knows about jumps prices the risk correctly but cannot remove it with the underlying alone. Bakshi, Cao and Chen find the same on the S&P 500.

**Q19. Parameters change across subsamples. Is the model useless?**
A: It is a one-factor model of a world with at least two factors. Bates says so himself and proposes multifactor volatility. For pricing within a short window it is useful; as a stable description of the process it is not.

**Q20. What would change your conclusion?**
A: A long enough time series to detect jumps directly, or option data where stochastic volatility alone passes the time-series test. Our power calculation says how long the series would need to be.

## Код

**Q21. Did you use any existing implementation?**
A: No. QuantLib’s Bates engine and Monte Carlo are used only in tests, as referees for our pricer.

**Q22. How do I reproduce everything?**
A: Clone the repository and run `make all`. Data downloads are cached; the ZIP contains the processed cache.
