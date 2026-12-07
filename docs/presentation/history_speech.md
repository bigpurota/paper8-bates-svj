# Jumps and Stochastic Volatility

Team 12 · Paper 8 · English speaker notes

The slide budgets total 14 minutes 40 seconds, with 20 seconds in reserve. Use the remaining time on each slide to explain the figure or table.

## 1. Jumps and stochastic volatility (0:15) · {{team.speaker.1}}

We revisit David Bates’s question about Deutsche mark options. Does the smile reflect stochastic volatility, jumps, or both? We reproduce his pricing benchmark and take the same question to Bitcoin options on Deribit.

## 2. One volatility cannot fit every strike (0:50) · {{team.speaker.2}}

These are actual trades for {{history.smile.scope}}. We aggregate {{history.smile.trades}} executions and compare the smile with a constant-volatility curve. The implied distribution estimated on these strikes has excess kurtosis of {{us.smile.kurt_example}}. This single expiry illustrates the problem. A volatility calibrated near the money can give poor prices elsewhere on the smile. Two Black–Scholes assumptions can fail here: a constant volatility and a continuous price path. If either fails, prices misvalue the tails and a delta hedge leaves risk behind. The next question is which failure explains that shape.

## 3. Volatile volatility, jumps, or both? (1:15) · {{team.speaker.3}}

Variance can change from week to week. Mixing returns from low- and high-variance states generates heavier tails. A jump gives us another way to generate a large return, even over a short horizon. These mechanisms can fit some of the same prices. Bates compares the amount of variance movement required by the smile with the movement measured from the weekly estimates. His claim is that the mark smile reflects fear of rare large jumps rather than volatile volatility, because stochastic volatility fits the smile only with a volatility of variance twice what the weekly series shows. The weakest steps are that he has only two maturity bins and a futures series with little power to see jumps. We test both on bitcoin options, which trade dozens of maturities. In the literature this sits between Heston’s stochastic volatility and Bakshi, Cao and Chen, who ask what the models mean for hedging.

## 4. The model nests both mechanisms (0:40) · {{team.speaker.4}}

The diffusion has instantaneous variance V. The final term adds jumps with intensity lambda-star under the pricing measure. We compare five specifications. Black–Scholes has one volatility per Wednesday. DV lets variance evolve deterministically, and DVJD adds jumps to that model. SV allows variance to move randomly. SVJD adds jumps to SV. Using the same observations and price loss gives a meaningful comparison of in-sample fit.

## 5. From prices to a variance series (0:45) · {{team.speaker.5}}

Bates uses {{paper.trades}} trades on {{paper.wednesdays}} Wednesdays. He estimates shared structural parameters and one latent variance for each Wednesday. He can then compare the volatility-of-variance parameter implied by the option cross-section with a separate estimate from that variance series. We reproduce all {{history.table1.n}} of the paper’s Table 1 Fourier prices, with a maximum absolute error of {{us.table1.maxdiff}} cents. We fit the Bitcoin panel by concentrated nonlinear least squares. Bates models the dependence in grouped price errors with generalized least squares.

## 6. Bates’s answer on the mark (0:30) · {{team.speaker.6}}

For the Deutsche mark, the volatility of variance is {{paper.sv.options}} from option prices and {{paper.sv.series}} from the weekly series. The corresponding half-lives are {{history.paper.halflives}} months. Bates rejects equality of the variance parameters. His joint restriction changes the inferred jump process substantially. We will come back to that change when we discuss how to interpret the Bitcoin fit.

## 7. The variance distribution in the paper and in bitcoin (1:30) · {{team.speaker.7}}

Our historical fit uses {{history.panel}}. Searches start on {{history.schedule.start}}. {{history.archive}} The fitted sample uses eligible observations from the available windows and has gaps. For Bitcoin, volatility of variance from the option panel is {{us.sv.sigma_v_options}}. From the weekly variance series it is {{us.sv.sigma_v_series}}, a ratio of {{us.sv.ratio}}. The histograms divide each variance by its own sample mean. A two-step Wald test of equal volatility of variance, with standard errors from {{history.wald.draws}} whole-week bootstrap draws, gives chi-square {{history.wald.sigma_v.chi2}} and p = {{history.wald.sigma_v.p}}. The two-year control gives p = {{control.wald.sigma_v.p}}. {{control.r7.sentence}} So bitcoin repeats Bates’s inconsistency, and more strongly. {{control.r9.sentence}} {{us.jump.test_sentence}}

## 8. Evidence side by side (1:30) · {{team.speaker.8}}

SVJD has the highest in-sample pseudo-likelihood. It reduces squared error by {{history.sv.sse_gain}} against SV. The order of SV and DVJD reverses relative to Bates, with a Bitcoin pseudo-log-likelihood difference of {{history.sv.fitgap}} for SV minus DVJD. The option and series half-lives are {{history.sv.halflives}} months for Bitcoin, longer than in Bates.

{{history.forward.speech}}

The independently fitted original control covers {{history.control.period}} and has {{history.control.panel}}. It retains the model order and gives an option-to-series ratio of {{history.control.ratio}}. The historical ATM input is {{history.atm}} from {{history.atm.n}} early calibration trades, compared with {{history.control.atm}} from {{history.control.atm.n}} in the control. This scale determines the moneyness bands, so the two panels differ in both calendar and which trades qualify. The early scale is estimated from thin support.

## 9. Can weekly futures returns see the jumps? (1:10) · {{team.speaker.9}}

Bates reports excess kurtosis of {{paper.t7.kurt_all}} before removing the Plaza week and {{paper.t7.kurt_ex}} after removing it. In our {{history.returns.n}} usable same-contract Bitcoin weeks, it falls from {{us.t7.kurt_all}} to {{us.t7.kurt_ex}} after dropping the largest absolute return, the week ending {{history.returns.outlier}}. Given the option-implied variance, Bates could not reject no jumps in futures returns, p = {{paper.t6.p_no_jumps}}. On {{history.t6.weeks}} bitcoin weeks the likelihood ratio is {{history.t6.lr}} and the bootstrap p is at most {{history.t6.p}}, with the two failed draws counted against the null.

In a simulation with the paper’s jump frequency and size and known variance dynamics, a weekly returns test has {{history.power.104}} power at 104 weeks and {{history.power.385}} at 385 weeks. {{us.power.years80_sentence}} Those are conditional simulation results for Bates-scale jumps. Bitcoin’s jump distribution and variance dynamics may differ.

## 10. Which maturity profile does bitcoin show? (0:45) · {{team.speaker.10}}

We compare the market and two fitted models on identical strike support. {{history.u1.levels}} At the shortest maturity the flat-volatility calculation on the same strikes gives {{history.u1.short_flat}}, compared with {{history.u1.short_market}} in market prices. In the baseline strip comparison, {{history.u1.short_result}}. {{history.u1.long_result}} Only {{history.u1.wide}} comparable strips pass the wide-strike rule, and convexity adjustment changes the shortest-horizon comparison. This limits what the short-maturity profile establishes about jumps.

## 11. Which model prices best and which hedges best? (1:30) · {{team.speaker.11}}

We estimate parameters and variance from the previous completed Wednesday cross-section. We predict the next option premium conditional on the observed next-week forward. Price RMSE in fixed 0.0001 BTC ticks, ordered BS, SV and SVJD, is {{history.u2.prices}}. Implied-volatility RMSE in percentage points is {{history.u2.iv}}.

For the hedge we hold the same option through the following Wednesday. The model and sizing input precede the opening executions. We use same-expiry futures trades and the inverse contract payoff. Gross P&L standard deviations in the same model order are {{history.u2.hedges}} BTC, against {{history.u2.unhedged}} BTC unhedged. {{us.u2.best_price_model}} prices best and {{us.u2.best_hedge_model}} has the lowest gross hedge dispersion. Every model’s delta hedge removes at least {{history.u2.hedge_cut}} of the unhedged dispersion. What remains includes jump risk that a futures hedge cannot remove. That is the answer to lecture 4’s question about the hedge: the better pricing model is not the better hedge here. {{history.u2.coverage}}. The ranks are descriptive and exclude fees and trading costs.

## 12. What can move the conclusion? (1:40) · {{team.speaker.12}}

The paper’s free options fit in Table 2 estimates {{paper.free_jump_frequency}} jumps a year with jump-size dispersion of {{paper.free_jump_size}}. Table 5, with a joint restriction, estimates {{paper.jumps.frequency}} a year with dispersion of {{paper.jumps.size}}. In the free model, jumps account for {{paper.free_jump_share}} of stationary variance. Frequency and size can trade off, even when both specifications describe the same options. On bitcoin, changing only the estimator moves the jump intensity from {{u3.lam.min}} to {{u3.lam.max}} a year, while the option-to-series ratio stays between {{u3.ratio.min}} and {{u3.ratio.max}}. The paper also has only two maturity bins, and its futures tails are sensitive to the Plaza week. That week was a scheduled G5 meeting, and one event cannot separate a jump risk premium from a peso problem. The likelihood-ratio tests sit on the boundary of the parameter space with correlated errors, so a p-value below ten to the minus sixteen overstates precision. Missing baselines are asymmetric Kou jumps and a second variance factor. And this is a currency result; lecture 4 warns against carrying it to index options, and bitcoin is a third asset class. Our position: both mechanisms matter. Stochastic volatility alone needs {{us.sv.ratio}} times the series value, and bitcoin options reject zero jumps, but neither options nor the weekly series pin down the jump size.

## 13. Could this be overfitted? (1:20) · {{team.speaker.13}}

Nested models always raise in-sample fit, so we also price one week ahead, where SVJD still has the lowest error. The jump test sits on a boundary, so we simulate its null from the fitted stochastic-volatility model: {{us.jump.null_summary}}. Errors across {{us.n_trades}} trades are correlated, so standard errors use whole-week bootstrap draws. The design was frozen before the bitcoin fits, and every later change is dated in the deviation log. We also generated stochastic volatility with zero jumps under the original 104-Wednesday design. {{us.sims.SV.false_jump_sentence}} {{us.sims.SV.constrained_sentence}} {{us.sims.SV.recovery_sentence}} This is a check under known truth using the original geometry. It does not measure test size or power for a longer panel with archive gaps.

## 14. What did we learn and what would we test next? (1:00) · {{team.speaker.14}}

{{us.answer_sentence}} {{us.jump.test_sentence}} {{us.jump.size_sentence}} The two-year comparison retains the broad differences across models. The weekly forecast and the hedge favor different models under their respective measures. With three more months we would let short-run and persistent variance move separately, fit asymmetric jumps with a likelihood profile of the bitcoin jump size, and run the same test on ETH and S&P 500 options to compare jump premia across asset classes.

## Backup prompts

**B3 · Data and conventions.** The original all-fills IV audit gives {{iv.primary.all_fills}} on BTC in the primary window and {{iv.original.all_fills}} across all archived inverse BTC and ETH fills. The original threshold is {{iv.original.required}}. The available-IV denominators are the same in these two scopes. The amended native-forward comparison gives {{iv.native.agreement}} on the four designated dates and supports the convention. We retain trades independently of whether reported IV agrees.

**B4 · Known-design simulations.** Report the exact interval on the valid simulated panels and distinguish the simulated null from the bootstrap calibrated on the observed BTC panel.

**B5 · Calendar control.** The archived historical schedule has gaps before the original period, and only {{history.atm.n}} near-ATM trades set the early moneyness scale. Both calibrations follow their respective fixed designs.

**B6 · Extra diagnostics.** {{history.stability}}. {{iv.variants}} The narrower common forward support should be read alongside counts from each method’s own support. The point estimates are in `results/{{run.id}}/forward_points/r3_r6.csv`.

**B7 · Estimator.** Bates’s footnote 17 says his jumps were economically insignificant under OLS. On the two-year control, NL-OLS, Bates-style NL-GLS and IV-weighted NL-OLS give option-to-series ratios {{u3.ols.ratio}}, {{u3.gls.ratio}} and {{u3.iv_weighted.ratio}}, but jump intensities {{u3.ols.lam}}, {{u3.gls.lam}} and {{u3.iv_weighted.lam}} a year.

**B8 · The mark with spot data.** On BIS spot data for 1984–1991, the no-jump test with Bates’s jump marks gives LR {{u5.spot.lr}}, bootstrap p = {{u5.spot.p_boot}} and chi-bar-square p = {{u5.spot.p_chi}}. Without the Plaza week ending {{u5.spot.ex_date}} the LR is {{u5.spot.ex_lr}}. For {{u5.modern.period}} the LR is {{u5.modern.lr}}, and dropping the week of {{u5.modern.ex_date}} leaves {{u5.modern.ex_lr}}. EVZ implied variance has half-life {{u5.evz.half_life}} months, close to Bates’s {{paper.sv.series_half_life}}.

**B9 · Volatility risk premium.** On the two-year calendar, DVOL implies {{u6.implied_vol}} volatility on average against {{u6.realized_vol}} realized over the next week; the premium is positive in {{u6.positive}} of weeks but has t = {{u6.t}}. Options β* is {{control.wald.beta.options}} against the series β {{control.wald.beta.series}}, p = {{control.wald.beta.p}}.

**B10 · Paper inconsistencies.** Four printing inconsistencies, all checked against the scans: the Table 4 SV row, the Table 4 period label, the Table 5 jump dispersion and the sample end date.
