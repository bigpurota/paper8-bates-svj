# Jumps and Stochastic Volatility

Team 12 · Paper 8 · English speaker notes

The slide budgets total 14 minutes 40 seconds, with 20 seconds in reserve. Use the remaining time on each slide to explain the figure or table.

## 1. Jumps and stochastic volatility (0:15)

We revisit David Bates’s question about Deutsche mark options. Does the smile reflect stochastic volatility, jumps, or both? We reproduce his pricing benchmark and take the same question to Bitcoin options on Deribit.

## 2. One volatility cannot fit every strike (0:45)

These are actual trades for BTC-29JAN27, 2026-12-02, 33 strikes. We aggregate 1,029 executions and compare the smile with a constant-volatility curve. The implied distribution estimated on these strikes has excess kurtosis of 1.88. This single expiry illustrates the problem. A volatility calibrated near the money can give poor prices elsewhere on the smile. Two Black–Scholes assumptions can fail here: a constant volatility and a continuous price path. If either fails, prices misvalue the tails and a delta hedge leaves risk behind. The next question is which failure explains that shape.

## 3. Volatile volatility, jumps, or both? (1:20)

Variance can change from week to week. Mixing returns from low- and high-variance states generates heavier tails. A jump gives us another way to generate a large return, even over a short horizon. Bates compares the amount of variance movement required by the smile with the movement measured from the weekly estimates. His claim is that the mark smile reflects fear of rare large jumps rather than volatile volatility, because stochastic volatility fits the smile only with a volatility of variance twice what the weekly series shows. The weakest steps are two. He has only two maturity bins. And his weekly futures test does not confirm the jumps, p = 0.117, although at his 385 weeks a test with known variance would detect Bates-sized jumps 90.4% of the time. We test the first on bitcoin options, which trade dozens of maturities, and the second with a power simulation. In the literature this sits between Heston’s stochastic volatility and Bakshi, Cao and Chen, and before the affine jump models of Duffie, Pan and Singleton.

## 4. The model nests both mechanisms (0:30)

The diffusion has instantaneous variance V. The final term adds jumps with intensity lambda-star under the pricing measure. We compare five specifications. Black–Scholes has one volatility per Wednesday. DV lets variance evolve deterministically, and DVJD adds jumps to that model. SV allows variance to move randomly. SVJD adds jumps to SV. Using the same observations and price loss gives a meaningful comparison of in-sample fit.

## 5. From prices to a variance series (0:40)

Bates uses 19,689 trades on 372 Wednesdays. He estimates shared structural parameters and one latent variance for each Wednesday. He can then compare the volatility-of-variance parameter implied by the option cross-section with a separate estimate from that variance series. We reproduce all 25 European Fourier prices of the paper’s Table 1, with a maximum absolute error of 0.000496 cents; we did not attempt his American prices. We fit the Bitcoin panel by concentrated nonlinear least squares. Bates models the dependence in grouped price errors with generalized least squares.

## 6. Bates’s answer on the mark (0:30)

For the Deutsche mark, the volatility of variance is 0.285 from option prices and 0.140 from the weekly series. The corresponding half-lives are 6.4 and 2.3 months. Bates rejects equality of the variance parameters. His joint restriction changes the inferred jump process substantially. We will come back to that change when we discuss how to interpret the Bitcoin fit.

## 7. The variance distribution in the paper and in bitcoin (1:35)

Our historical fit uses 50,593 trades on 117 Wednesdays, 2019-05-01 to 2026-12-02, but 104 of 117 Wednesdays and 94.5% of trades fall in 2024-12-04 to 2026-11-25. Searches start on 2016-11-30. 1,243/4,184 scheduled windows archived. 2,941 documented unavailable. The fitted sample has gaps. For Bitcoin, volatility of variance from the option panel is 1.374. From the weekly variance series it is 0.4308, a ratio of 3.19. The histograms divide each variance by its own sample mean. A two-step Wald test of equal volatility of variance, with standard errors from 200 whole-week bootstrap draws, gives z = 9.7, p < 0.001. The two-year control, on largely the same Wednesdays, gives z = 7.7. So on the Wald test bitcoin repeats the direction of Bates’s inconsistency, with a larger point ratio, 3.19 against his 2.04; we did not test that difference. On the two-year control, Bates's joint restriction test gives LR 157.3 and bootstrap p = 0.040: that rejects at 5% but not at our preregistered 1% criterion, and 0.040 is the smallest p possible with 7 failed draws. Given that restriction, jumps are still needed: LR 5,047, bootstrap p = 0.020. The separate BTC bootstrap rejects zero jump intensity: LR 5,840, 1 of 200 fitted-SV null draws as large, conditional p ≤ 2/201.

## 8. Evidence side by side (1:30)

SVJD has the highest in-sample pseudo-likelihood. It reduces squared error by 10.9% against SV. The order of SV and DVJD reverses relative to Bates, with a pseudo-log-likelihood difference of -859.6 for SV minus DVJD. The option and series half-lives are 20.04 and 10.10 months here but 8.63 and 1.91 on the two-year control, so persistence is not precisely identified.

Forward check: 2,420 trades on 70 Wednesdays priced by all four forwards. On those trades every forward gives Bates's model order. On those shared trades the option-to-series ratio ranges from 2.887 to 2.916. On each forward's own support it is 3.19, 3.21 and 2.78, but 1.17 for the cross-fitted IV forward, whose wider 211-Wednesday sample has a far more volatile weekly series.

The separately fitted original control has 45,684 trades on 104 Wednesdays. It keeps the model order and gives a ratio of 3.27. It is not an independent sample: all its Wednesdays are in the historical panel and carry 94.5% of our trades. The panels differ in 13 sparse or edge Wednesdays and in the ATM scale that sets the moneyness bands, 82.77% from 3 early trades against 45.434% from 2,690.

## 9. Can weekly futures returns see the jumps? (1:15)

Bates reports excess kurtosis of 1.00 with the Plaza week and 0.08 without it. In our 105 bitcoin weeks it falls from 1.20 to 0.88 after dropping the week ending 2026-02-04. Given option variance, Bates could not reject no jumps in futures returns: p = 0.343 with SVJD variance, 0.117 with the constrained one. On 105 bitcoin weeks the likelihood ratio is 3.35 and the bootstrap p is at most 0.31, counting 2 failed draws against the null. But our weekly fit gives option variance zero weight, so it is in effect a constant-variance test.

With Bates’s jump sizes and known variance, the test has 54.4% power at 104 weeks and 90.4% at 385, his sample length. That is an upper bound. So his non-rejection means either fewer physical jumps than options imply, from a jump premium or a peso problem, or power lost by estimating the variance and the marks. Two years of bitcoin are a weak test, and power at bitcoin’s own scale was not simulated.

## 10. Which maturity profile does bitcoin show? (0:45)

Market excess kurtosis 3.20 at 0–2 days and -0.15 at 183–365 days. At the shortest maturity the flat-volatility calculation on the same strikes gives 4.61, compared with 3.20 in market prices. On identical strike support, with t-statistics clustered by date and expiry, SV is closer at 2–7 days (|t| = 4.2). SVJD is closer at 7–30 and 30–90 days (t = 15.8, 2.8). No significant difference at 0–2, 90–183 and 183–365 days (|t| ≤ 1.4). Only 6 strips pass the wide-strike rule, and convexity affects the shortest horizon, so this profile is descriptive about jumps.

## 11. Which model prices best and which hedges best? (1:25)

We estimate parameters and variance from the previous completed Wednesday cross-section. We predict the next option premium conditional on the observed next-week forward. Price RMSE in fixed 0.0001 BTC ticks, ordered BS, SV and SVJD, is 44.17 / 41.17 / 39.80. Implied-volatility RMSE in percentage points is 8.75 / 4.87 / 3.92.

For the hedge we hold the same option through the following Wednesday. The model and sizing input precede the opening executions. We use same-expiry futures trades and the inverse contract payoff. Gross P&L standard deviations in the same model order are 0.007663 / 0.008040 / 0.008046 BTC, against 0.022311 BTC unhedged. SVJD prices best and BS has the lowest gross hedge dispersion. Every model’s delta hedge removes at least 63.9% of the unhedged dispersion. What remains includes jump risk that a futures hedge cannot remove. So in this sample the best pricing model does not give the lowest hedge dispersion, but the three hedge SDs lie within 5% and are untested. For lecture 4’s question, a richer model does not improve a futures-only delta hedge here. The ranks are descriptive and exclude fees.

## 12. What can move the conclusion? (1:45)

The paper’s free options fit in Table 2 estimates 15.01 jumps a year with jump-size dispersion of 1.9%. Table 5, with a joint restriction, estimates 0.55 a year with dispersion of 7.6%. In the free model, jumps account for about 18–20% of stationary variance. Frequency and size can trade off, even when both specifications describe the same options. On the bitcoin control, changing only the estimator moves the jump intensity from 4.5 to 20.5 a year, or 33 at a parameter bound, while the option-to-series ratio stays between 2.55 and 3.27. The paper also has only two maturity bins, and its futures tails are sensitive to the Plaza week. That week was a scheduled G5 meeting, and one event cannot separate a jump risk premium from a peso problem. The likelihood-ratio tests sit on the boundary of the parameter space with correlated errors, so a p-value below ten to the minus sixteen overstates precision; we quote our own only as below 0.001. Missing baselines are asymmetric Kou jumps and a second variance factor. And this is a currency result; lecture 4 warns against carrying it to index options, and bitcoin is a third asset class. Our position: both mechanisms matter. Stochastic volatility alone needs 3.19 times the series value, and bitcoin options reject zero jumps under a conditional bound, but neither options nor the weekly series pin down the jump size.

## 13. Could this be overfitted? (1:15)

Nested models always raise in-sample fit, so we also price one week ahead: SVJD still has the lowest error, untested. The jump test sits on a boundary, so we simulate its null from the fitted stochastic-volatility model: 1 of 200 null LRs reach the observed 5,840, conditional p ≤ 2/201. The free SVJD fit sits at a bound for beta-star, and the null refits use the same bounds. Standard errors use whole-week bootstrap draws. The design was frozen before the bitcoin fits; every later change is dated in the deviation log. We fitted 21 panel specifications, listed in the README. Parameters are unstable, as in Bates’s Table 4: on 4 complete half-years, equal volatility of variance is rejected with p = 0.004. The two-year control shares most of our Wednesdays, so it is no independent check. We also simulated panels without jumps. The constrained model exceeded the 0.03 cutoff for the square root of jump variance in 72 of 98 fits, or 73.5%, against the allowed 20%.

## 14. What did we learn and what would we test next? (1:10)

Options need 3.19 times the volatility of variance seen in their own weekly series (Wald z = 9.7, p < 0.001), as Bates found for the mark. The separate BTC bootstrap rejects zero jump intensity: LR 5,840, 1 of 200 fitted-SV null draws as large, conditional p ≤ 2/201. Constrained BTC jump size remains unidentified: with no jumps in the simulated truth, the constrained model still reports sizeable jumps in 72/98 panels (limit 20%), although it recovers jump intensity and size in 20/20 and 20/20 panels with jumps. SVJD forecasts prices best one week ahead, but for a futures delta hedge no richer model beats Black–Scholes. With three more months we would let short-run and persistent variance move separately, fit asymmetric jumps with a likelihood profile of the bitcoin jump size, and run the same test on ETH and S&P 500 options to compare jump premia across asset classes.

## Backup prompts

**B3 · Data and conventions.** The original all-fills IV audit gives 85.41% (51,664/60,492) on BTC in the primary window and 54.86% (454,737/828,951) across all archived inverse BTC and ETH fills. The original threshold is 95%. The available-IV denominators are the same in these two scopes. The amended native-forward comparison gives 100.00% (905/905) on the four designated dates and supports the convention. We retain trades independently of whether reported IV agrees.

**B4 · Known-design simulations.** In the jump world the variance restriction is rejected in 20/20, 95% CI 83.2%–100.0%, and the separate SVJDC run recovers the jump intensity and size within two standard errors in 20/20 and 20/20 panels. The free SVJD reports a sizeable jump component in SV panels, 20/20 (limit 20%: fail), and in Black–Scholes panels, 20/20 (limit 20%: fail): those two failures are why its jump share is shown only next to a null distribution. Distinguish the simulated null from the bootstrap calibrated on the observed BTC panel.

**B5 · Calendar control.** The archived historical schedule has gaps before the original period, and only 3 near-ATM trades set the early moneyness scale. Both calibrations follow their respective fixed designs. The two-year control is not an independent sample: all 104 of its Wednesdays are among the historical 117, carrying 47,801 of 50,593 historical trades (94.5%). Its half-lives are 8.63 and 1.91 months against 20.04 and 10.10, so the long historical half-lives depend on the early weeks and the ATM scale.

**B5a · Table 2.** Bates’s Table 2 next to ours. SVJD β* = 0.001 at its bound, so its half-life is not an estimate; the bound can only lower the SVJD fit, which makes the jump likelihood ratio conservative. We leave the bitcoin jump mean and dispersion out, as on B7, because the constrained model fails the known-truth size check.

**B6 · Extra diagnostics.** The registered half-year test is incomplete (13 of 21 SV halves too sparse). On the 4 complete interior halves 2025-H1–2026-H2 a diagonal Wald test rejects equal SV σv (χ²(3) = 13.3, p = 0.004) and β* (χ²(3) = 28.8, p < 0.001). Historical panel: joint tests by forward not run (R3–R6 points only). Two-year control: R7 by forward in B6c; R9 for the primary forward. The narrower common forward support should be read alongside counts and ratios from each method’s own support. On each forward's own support the option-to-series ratio is 3.19, 3.21 and 2.78 for the index × basis, nearest futures and call–put parity forwards, but only 1.17 for the cross-fitted IV forward, whose 33,709 trades span 211 Wednesdays. Its options give a volatility of variance of 1.49, close to the primary 1.37, while its weekly series gives 1.27 against 0.43; so the drop comes with the wider sample, not with the forward alone. The point estimates are in `results/cuda-btc-historical-20261204/forward_points/r3_r6.csv`.

**B7 · Estimator.** Bates’s footnote 17 says his jumps were economically insignificant under OLS. On the two-year control, NL-OLS, Bates-style NL-GLS and IV-weighted NL-OLS give option-to-series ratios 3.27, 2.55 and 3.06, but jump intensities 20.5, 4.5 and 33.1 a year; IV-weighted NL-OLS reaches 33 with σv at its bound, so the interior range is 4.5 to 20.5. We report no jump size or jump share from these fits.

**B8 · The mark with spot data.** On BIS spot data for 1984–1991, the no-jump test with Bates’s jump marks gives LR 1.32, bootstrap p = 0.020 and chi-bar-square p = 0.125. Without the Plaza week ending 1985-09-25 the LR is 0.00. For 1999–2026 the LR is 43.9, and dropping the week of 2008-12-17 leaves 1.61; the trimmed bootstrap still rejects (p = 0.002). With constant variance in the test, that may reflect volatility clustering rather than jumps. EVZ implied variance has half-life 2.27 months, close to Bates’s 2.3.

**B9 · Volatility risk premium.** On the two-year calendar, the square root of mean DVOL-implied variance is 45.8% against 41.9% for realized variance over the next week; the premium is positive in 78% of weeks but has t = 1.05, p = 0.29. Options β* is 0.96 against the series β 4.36, p = 0.085, but the series β is biased upward at this length (simulated mean 3.85 for a true 1.5).

**B10 · Paper inconsistencies.** Four printing inconsistencies, all checked against the scans: the Table 4 SV row, the Table 4 period label, the Table 5 jump dispersion and the sample end date.
