# Jumps and Stochastic Volatility

Team 12 · Paper 8 · English speaker notes

The slide budgets total 14 minutes 40 seconds, with 20 seconds in reserve. Use the remaining time on each slide to explain the figure or table.

## 1. Jumps and stochastic volatility (0:15) · {{team.speaker.1}}

We revisit David Bates’s question about Deutsche mark options. Does the smile reflect stochastic volatility, jumps, or both? We reproduce his pricing benchmark and take the same question to Bitcoin options on Deribit.

## 2. One volatility cannot fit every strike (0:45) · {{team.speaker.2}}

These are actual trades for {{history.smile.scope}}. We aggregate {{history.smile.trades}} executions and compare the smile with a constant-volatility curve. The implied distribution estimated on these strikes has excess kurtosis of {{us.smile.kurt_example}}. This single expiry illustrates the problem. A volatility calibrated near the money can give poor prices elsewhere on the smile. Two Black–Scholes assumptions can fail here: a constant volatility and a continuous price path. If either fails, prices misvalue the tails and a delta hedge leaves risk behind. The next question is which failure explains that shape.

## 3. Volatile volatility, jumps, or both? (1:20) · {{team.speaker.3}}

Variance can change from week to week. Mixing returns from low- and high-variance states generates heavier tails. A jump gives us another way to generate a large return, even over a short horizon. Bates compares the amount of variance movement required by the smile with the movement measured from the weekly estimates. His claim is that the mark smile reflects fear of rare large jumps rather than volatile volatility, because stochastic volatility fits the smile only with a volatility of variance twice what the weekly series shows. The weakest steps are two. He has only two maturity bins. And his weekly futures test does not confirm the jumps, p = {{paper.t6.p_no_jumps}}, although at his {{paper.t6.n}} weeks a test with known variance would detect Bates-sized jumps {{history.power.385}} of the time. We test the first on bitcoin options, which trade dozens of maturities, and the second with a power simulation. In the literature this sits between Heston’s stochastic volatility and Bakshi, Cao and Chen, and before the affine jump models of Duffie, Pan and Singleton.

## 4. The model nests both mechanisms (0:30) · {{team.speaker.4}}

The diffusion has instantaneous variance V. The final term adds jumps with intensity lambda-star under the pricing measure. We compare five specifications. Black–Scholes has one volatility per Wednesday. DV lets variance evolve deterministically, and DVJD adds jumps to that model. SV allows variance to move randomly. SVJD adds jumps to SV. Using the same observations and price loss gives a meaningful comparison of in-sample fit.

## 5. From prices to a variance series (0:40) · {{team.speaker.5}}

Bates uses {{paper.trades}} trades on {{paper.wednesdays}} Wednesdays. He estimates shared structural parameters and one latent variance for each Wednesday. He can then compare the volatility-of-variance parameter implied by the option cross-section with a separate estimate from that variance series. We reproduce all {{history.table1.n}} European Fourier prices of the paper’s Table 1, with a maximum absolute error of {{us.table1.maxdiff}} cents; we did not attempt his American prices. We fit the Bitcoin panel by concentrated nonlinear least squares. Bates models the dependence in grouped price errors with generalized least squares.

## 6. Bates’s answer on the mark (0:30) · {{team.speaker.6}}

For the Deutsche mark, the volatility of variance is {{paper.sv.options}} from option prices and {{paper.sv.series}} from the weekly series. The corresponding half-lives are {{history.paper.halflives}} months. Bates rejects equality of the variance parameters. His joint restriction changes the inferred jump process substantially. We will come back to that change when we discuss how to interpret the Bitcoin fit.

## 7. The variance distribution in the paper and in bitcoin (1:35) · {{team.speaker.7}}

Our historical fit uses {{history.panel}}, but {{overlap.span}}. Searches start on {{history.schedule.start}}. {{history.archive}} The fitted sample has gaps. For Bitcoin, volatility of variance from the option panel is {{us.sv.sigma_v_options}}. From the weekly variance series it is {{us.sv.sigma_v_series}}, a ratio of {{us.sv.ratio}}. The histograms divide each variance by its own sample mean. A two-step Wald test of equal volatility of variance, with standard errors from {{history.wald.draws}} whole-week bootstrap draws, gives z = {{history.wald.sigma_v.z}}, p {{history.wald.sigma_v.pr}}. The two-year control, on largely the same Wednesdays, gives z = {{control.wald.sigma_v.z}}. So on the Wald test bitcoin repeats the direction of Bates’s inconsistency, with a larger point ratio, {{us.sv.ratio}} against his {{paper.sv.ratio_text}}; we did not test that difference. {{control.r7.speech}} {{control.r9.speech}} {{us.jump.test_sentence}}

## 8. Evidence side by side (1:30) · {{team.speaker.8}}

SVJD has the highest in-sample pseudo-likelihood. It reduces squared error by {{history.sv.sse_gain}} against SV. The order of SV and DVJD reverses relative to Bates, with a pseudo-log-likelihood difference of {{history.sv.fitgap}} for SV minus DVJD. The option and series half-lives are {{history.sv.halflives}} months here but {{control.sv.halflives}} on the two-year control, so persistence is not precisely identified.

{{history.forward.speech_short}}

The separately fitted original control has {{history.control.panel}}. It keeps the model order and gives a ratio of {{history.control.ratio}}. It is not an independent sample: all its Wednesdays are in the historical panel and carry {{overlap.share}} of our trades. The panels differ in {{overlap.other}} sparse or edge Wednesdays and in the ATM scale that sets the moneyness bands, {{history.atm}} from {{history.atm.n}} early trades against {{history.control.atm}} from {{history.control.atm.n}}.

## 9. Can weekly futures returns see the jumps? (1:15) · {{team.speaker.9}}

Bates reports excess kurtosis of {{paper.t7.kurt_all}} with the Plaza week and {{paper.t7.kurt_ex}} without it. In our {{history.returns.n}} bitcoin weeks it falls from {{us.t7.kurt_all}} to {{us.t7.kurt_ex}} after dropping the week ending {{history.returns.outlier}}. Given option variance, Bates could not reject no jumps in futures returns: p = {{paper.t6.p_no_jumps_svjd}} with SVJD variance, {{paper.t6.p_no_jumps}} with the constrained one. On {{history.t6.weeks}} bitcoin weeks the likelihood ratio is {{history.t6.lr}} and the bootstrap p is at most {{history.t6.p}}, counting {{history.t6.failed}} failed draws against the null. But our weekly fit gives option variance zero weight, so it is in effect a constant-variance test.

With Bates’s jump sizes and known variance, the test has {{history.power.104}} power at 104 weeks and {{history.power.385}} at {{paper.t6.n}}, his sample length. That is an upper bound. So his non-rejection means either fewer physical jumps than options imply, from a jump premium or a peso problem, or power lost by estimating the variance and the marks. Two years of bitcoin are a weak test, and power at bitcoin’s own scale was not simulated.

## 10. Which maturity profile does bitcoin show? (0:45) · {{team.speaker.10}}

{{history.u1.levels}} At the shortest maturity the flat-volatility calculation on the same strikes gives {{history.u1.short_flat}}, compared with {{history.u1.short_market}} in market prices. On identical strike support, with t-statistics clustered by date and expiry, {{history.u1.short_result}}. {{history.u1.long_result}} Only {{history.u1.wide}} strips pass the wide-strike rule, and convexity affects the shortest horizon, so this profile is descriptive about jumps.

## 11. Which model prices best and which hedges best? (1:25) · {{team.speaker.11}}

We estimate parameters and variance from the previous completed Wednesday cross-section. We predict the next option premium conditional on the observed next-week forward. Price RMSE in fixed 0.0001 BTC ticks, ordered BS, SV and SVJD, is {{history.u2.prices}}. Implied-volatility RMSE in percentage points is {{history.u2.iv}}.

For the hedge we hold the same option through the following Wednesday. The model and sizing input precede the opening executions. We use same-expiry futures trades and the inverse contract payoff. Gross P&L standard deviations in the same model order are {{history.u2.hedges}} BTC, against {{history.u2.unhedged}} BTC unhedged. {{us.u2.best_price_model}} prices best and {{us.u2.best_hedge_model}} has the lowest gross hedge dispersion. Every model’s delta hedge removes at least {{history.u2.hedge_cut}} of the unhedged dispersion. What remains includes jump risk that a futures hedge cannot remove. So in this sample the best pricing model does not give the lowest hedge dispersion, but the three hedge SDs lie within {{history.u2.hedge_gap}} and are untested. For lecture 4’s question, a richer model does not improve a futures-only delta hedge here. The ranks are descriptive and exclude fees.

## 12. What can move the conclusion? (1:45) · {{team.speaker.12}}

The paper’s free options fit in Table 2 estimates {{paper.free_jump_frequency}} jumps a year with jump-size dispersion of {{paper.free_jump_size}}. Table 5, with a joint restriction, estimates {{paper.jumps.frequency}} a year with dispersion of {{paper.jumps.size}}. In the free model, jumps account for {{paper.free_jump_share}} of stationary variance. Frequency and size can trade off, even when both specifications describe the same options. On the bitcoin control, changing only the estimator moves the jump intensity from {{u3.lam.min}} to {{u3.lam.max}} a year, or {{u3.lam.bound_short}} at a parameter bound, while the option-to-series ratio stays between {{u3.ratio.min}} and {{u3.ratio.max}}. The paper also has only two maturity bins, and its futures tails are sensitive to the Plaza week. That week was a scheduled G5 meeting, and one event cannot separate a jump risk premium from a peso problem. The likelihood-ratio tests sit on the boundary of the parameter space with correlated errors, so a p-value below ten to the minus sixteen overstates precision; we quote our own only as below 0.001. Missing baselines are asymmetric Kou jumps and a second variance factor. And this is a currency result; lecture 4 warns against carrying it to index options, and bitcoin is a third asset class. Our position: both mechanisms matter. Stochastic volatility alone needs {{us.sv.ratio}} times the series value, and bitcoin options reject zero jumps under a conditional bound, but neither options nor the weekly series pin down the jump size.

## 13. Could this be overfitted? (1:15) · {{team.speaker.13}}

Nested models always raise in-sample fit, so we also price one week ahead: SVJD still has the lowest error, untested. The jump test sits on a boundary, so we simulate its null from the fitted stochastic-volatility model: {{us.jump.null_summary}}. The free SVJD fit sits at a bound for beta-star, and the null refits use the same bounds. Standard errors use whole-week bootstrap draws. The design was frozen before the bitcoin fits; every later change is dated in the deviation log. We fitted {{spec.count}} panel specifications, listed in the README. Parameters are unstable, as in Bates’s Table 4: on {{history.stab.k}} complete half-years, equal volatility of variance is rejected with p {{history.stab.sigma_v.p}}. The two-year control shares most of our Wednesdays, so it is no independent check. We also simulated panels without jumps. {{us.sims.SV.constrained_sentence}}

## 14. What did we learn and what would we test next? (1:10) · {{team.speaker.14}}

{{us.answer_sentence}} {{us.jump.test_sentence}} {{us.jump.size_sentence}} SVJD forecasts prices best one week ahead, but for a futures delta hedge no richer model beats Black–Scholes. With three more months we would let short-run and persistent variance move separately, fit asymmetric jumps with a likelihood profile of the bitcoin jump size, and run the same test on ETH and S&P 500 options to compare jump premia across asset classes.

## Backup prompts

**B3 · Data and conventions.** The original all-fills IV audit gives {{iv.primary.all_fills}} on BTC in the primary window and {{iv.original.all_fills}} across all archived inverse BTC and ETH fills. The original threshold is {{iv.original.required}}. The available-IV denominators are the same in these two scopes. The amended native-forward comparison gives {{iv.native.agreement}} on the four designated dates and supports the convention. We retain trades independently of whether reported IV agrees.

**B4 · Known-design simulations.** In the jump world the variance restriction is rejected in {{sims.J.reject_svc}}, and the separate SVJDC run recovers the jump intensity and size within two standard errors in {{sims.svjdc.lam}} and {{sims.svjdc.delta}} panels. The free SVJD reports a sizeable jump component in SV panels, {{sims.SV.free_jump}}, and in Black–Scholes panels, {{sims.BS.free_jump}}: those two failures are why its jump share is shown only next to a null distribution. Distinguish the simulated null from the bootstrap calibrated on the observed BTC panel.

**B5 · Calendar control.** The archived historical schedule has gaps before the original period, and only {{history.atm.n}} near-ATM trades set the early moneyness scale. Both calibrations follow their respective fixed designs. {{overlap.sentence}} Its half-lives are {{control.sv.halflives}} months against {{history.sv.halflives}}, so the long historical half-lives depend on the early weeks and the ATM scale.

**B5a · Table 2.** Bates’s Table 2 next to ours. {{table2.bounds}}, so its half-life is not an estimate; the bound can only lower the SVJD fit, which makes the jump likelihood ratio conservative. We leave the bitcoin jump mean and dispersion out, as on B7, because the constrained model fails the known-truth size check.

**B6 · Extra diagnostics.** {{history.stability}}. {{iv.variants}} The narrower common forward support should be read alongside counts and ratios from each method’s own support. {{history.forward.own_ratio_sentence}} The point estimates are in `results/{{run.id}}/forward_points/r3_r6.csv`.

**B7 · Estimator.** Bates’s footnote 17 says his jumps were economically insignificant under OLS. On the two-year control, NL-OLS, Bates-style NL-GLS and IV-weighted NL-OLS give option-to-series ratios {{u3.ols.ratio}}, {{u3.gls.ratio}} and {{u3.iv_weighted.ratio}}, but jump intensities {{u3.ols.lam}}, {{u3.gls.lam}} and {{u3.iv_weighted.lam}} a year; {{u3.lam.bound_note}}, so the interior range is {{u3.lam.min}} to {{u3.lam.max}}. We report no jump size or jump share from these fits.

**B8 · The mark with spot data.** On BIS spot data for 1984–1991, the no-jump test with Bates’s jump marks gives LR {{u5.spot.lr}}, bootstrap p = {{u5.spot.p_boot}} and chi-bar-square p = {{u5.spot.p_chi}}. Without the Plaza week ending {{u5.spot.ex_date}} the LR is {{u5.spot.ex_lr}}. For {{u5.modern.period}} the LR is {{u5.modern.lr}}, and dropping the week of {{u5.modern.ex_date}} leaves {{u5.modern.ex_lr}}; the trimmed bootstrap still rejects (p = {{u5.modern.ex_p}}). With constant variance in the test, that may reflect volatility clustering rather than jumps. EVZ implied variance has half-life {{u5.evz.half_life}} months, close to Bates’s {{paper.sv.series_half_life}}.

**B9 · Volatility risk premium.** On the two-year calendar, the square root of mean DVOL-implied variance is {{u6.implied_vol}} against {{u6.realized_vol}} for realized variance over the next week; the premium is positive in {{u6.positive}} of weeks but has t = {{u6.t}}, p = {{u6.p}}. Options β* is {{control.wald.beta.options}} against the series β {{control.wald.beta.series}}, p = {{control.wald.beta.p}}, but the series β is biased upward at this length (simulated mean {{cir.beta.104.mean}} for a true {{cir.beta.104.truth}}).

**B10 · Paper inconsistencies.** Four printing inconsistencies, all checked against the scans: the Table 4 SV row, the Table 4 period label, the Table 5 jump dispersion and the sample end date.
