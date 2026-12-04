# Jumps and Stochastic Volatility

Team 12 · Paper 8 · English speaker notes

The slide budgets total 14 minutes 30 seconds, with 30 seconds in reserve. Use the remaining time on each slide to explain the figure or table.

## 1. Jumps and stochastic volatility (0:15) · {{team.speaker.1}}

We revisit David Bates’s question about Deutsche mark options. Does the smile reflect stochastic volatility, jumps, or both? We reproduce his pricing benchmark and take the same question to Bitcoin options on Deribit.

## 2. One volatility cannot fit every strike (0:50) · {{team.speaker.2}}

These are actual trades for {{history.smile.scope}}. We aggregate {{history.smile.trades}} executions and compare the smile with a constant-volatility curve. The implied distribution estimated on these strikes has excess kurtosis of {{us.smile.kurt_example}}. This single expiry illustrates the problem. A volatility calibrated near the money can give poor prices elsewhere on the smile. The next question is which feature of the process explains that shape.

## 3. Volatile volatility, jumps, or both? (0:55) · {{team.speaker.3}}

Variance can change from week to week. Mixing returns from low- and high-variance states generates heavier tails. A jump gives us another way to generate a large return, even over a short horizon. These mechanisms can fit some of the same prices. Bates compares the amount of variance movement required by the smile with the movement measured from the weekly estimates. Maturity gives us another way to compare the mechanisms later in the talk.

## 4. The model nests both mechanisms (1:30) · {{team.speaker.4}}

The diffusion has instantaneous variance V. The final term adds jumps with intensity lambda-star under the pricing measure. We compare five specifications. Black–Scholes has one volatility per Wednesday. DV lets variance evolve deterministically, and DVJD adds jumps to that model. SV allows variance to move randomly. SVJD adds jumps to SV. Using the same observations and price loss gives a meaningful comparison of in-sample fit.

## 5. From prices to a variance series (1:30) · {{team.speaker.5}}

Bates uses {{paper.trades}} trades on {{paper.wednesdays}} Wednesdays. He estimates shared structural parameters and one latent variance for each Wednesday. He can then compare the volatility-of-variance parameter implied by the option cross-section with a separate estimate from that variance series. We reproduce all {{history.table1.n}} of the paper’s Table 1 Fourier prices, with a maximum absolute error of {{us.table1.maxdiff}} cents. We fit the Bitcoin panel by concentrated nonlinear least squares. Bates models the dependence in grouped price errors with generalized least squares.

## 6. Bates’s answer on the mark (0:50) · {{team.speaker.6}}

For the Deutsche mark, the volatility of variance is {{paper.sv.options}} from option prices and {{paper.sv.series}} from the weekly series. The corresponding half-lives are {{history.paper.halflives}} months. Bates rejects equality of the variance parameters. His joint restriction changes the inferred jump process substantially. We will come back to that change when we discuss how to interpret the Bitcoin fit.

## 7. The variance distribution in the paper and in bitcoin (1:30) · {{team.speaker.7}}

Our historical fit uses {{history.panel}}. Searches start on {{history.schedule.start}}. {{history.archive}} The fitted sample uses eligible observations from the available windows and has gaps. For Bitcoin, volatility of variance from the option panel is {{us.sv.sigma_v_options}}. From the weekly variance series it is {{us.sv.sigma_v_series}}, a ratio of {{us.sv.ratio}}. The histograms divide each variance by its own sample mean. Joint SVC test status is {{us.lr.svc.p}}. {{us.jump.test_sentence}}

## 8. Evidence side by side (1:10) · {{team.speaker.8}}

SVJD has the highest in-sample pseudo-likelihood. It reduces squared error by {{history.sv.sse_gain}} against SV. The order of SV and DVJD reverses relative to Bates, with a Bitcoin pseudo-log-likelihood difference of {{history.sv.fitgap}} for SV minus DVJD. The option and series half-lives are {{history.sv.halflives}} months for Bitcoin, longer than in Bates.

{{history.forward.speech}}

The independently fitted original control covers {{history.control.period}} and has {{history.control.panel}}. It retains the model order and gives an option-to-series ratio of {{history.control.ratio}}. The historical ATM input is {{history.atm}} from {{history.atm.n}} early calibration trades, compared with {{history.control.atm}} from {{history.control.atm.n}} in the control. This scale determines the moneyness bands, so the two panels differ in both calendar and which trades qualify. The early scale is estimated from thin support.

## 9. Can weekly futures returns see the jumps? (0:50) · {{team.speaker.9}}

Bates reports excess kurtosis of {{paper.t7.kurt_all}} before removing the Plaza week and {{paper.t7.kurt_ex}} after removing it. In our {{history.returns.n}} usable same-contract Bitcoin weeks, it falls from {{us.t7.kurt_all}} to {{us.t7.kurt_ex}} after dropping the largest absolute return, the week ending {{history.returns.outlier}}. This is a descriptive comparison.

In a simulation with the paper’s jump frequency and size and known variance dynamics, a weekly returns test has {{history.power.104}} power at 104 weeks and {{history.power.385}} at 385 weeks. {{us.power.years80_sentence}} Those are conditional simulation results for Bates-scale jumps. Bitcoin’s jump distribution and variance dynamics may differ.

## 10. Which maturity profile does bitcoin show? (0:40) · {{team.speaker.10}}

We compare the market and two fitted models on identical strike support. {{history.u1.levels}} At the shortest maturity the flat-volatility calculation on the same strikes gives {{history.u1.short_flat}}, compared with {{history.u1.short_market}} in market prices. In the baseline strip comparison, {{history.u1.short_result}}. {{history.u1.long_result}} Only {{history.u1.wide}} comparable strips pass the wide-strike rule, and convexity adjustment changes the shortest-horizon comparison. This limits what the short-maturity profile establishes about jumps.

## 11. Which model prices best and which hedges best? (1:00) · {{team.speaker.11}}

We estimate parameters and variance from the previous completed Wednesday cross-section. We predict the next option premium conditional on the observed next-week forward. Price RMSE in fixed 0.0001 BTC ticks, ordered BS, SV and SVJD, is {{history.u2.prices}}. Implied-volatility RMSE in percentage points is {{history.u2.iv}}.

For the hedge we hold the same option through the following Wednesday. The model and sizing input precede the opening executions. We use same-expiry futures trades and the inverse contract payoff. Gross P&L standard deviations in the same model order are {{history.u2.hedges}} BTC, against {{history.u2.unhedged}} BTC unhedged. {{us.u2.best_price_model}} prices best and {{us.u2.best_hedge_model}} has the lowest gross hedge dispersion. {{history.u2.coverage}}. The ranks are descriptive and exclude fees and trading costs.

## 12. What can move the conclusion? (1:00) · {{team.speaker.12}}

The paper’s free options fit in Table 2 estimates {{paper.free_jump_frequency}} jumps a year with jump-size dispersion of {{paper.free_jump_size}}. Table 5, with a joint restriction, estimates {{paper.jumps.frequency}} a year with dispersion of {{paper.jumps.size}}. In the free model, jumps account for {{paper.free_jump_share}} of stationary variance. Frequency and size can trade off, even when both specifications describe the same options. The paper also has only two maturity bins, and its futures tails are sensitive to the Plaza week.

## 13. Could this be overfitted? (1:00) · {{team.speaker.13}}

We generated stochastic volatility with zero jumps under the original 104-Wednesday design. {{us.sims.SV.false_jump_sentence}} {{us.sims.SV.free_share_sentence}} {{us.sims.SV.constrained_sentence}} {{us.sims.SV.recovery_sentence}} This is a check under known truth using the original geometry. It does not measure test size or power for a longer panel with archive gaps. {{us.jump.presence_sentence}}

## 14. What did we learn and what would we test next? (1:30) · {{team.speaker.14}}

{{us.answer_sentence}} {{us.jump.test_sentence}} {{us.jump.size_sentence}} The two-year comparison retains the broad differences across models. The weekly forecast and the hedge favor different models under their respective measures. The next steps are to let short-run and persistent variance move separately, allow an asymmetric jump distribution, and compare jump risk across markets.

## Backup prompts

**B3 · Data and conventions.** The original all-fills IV audit gives {{iv.primary.all_fills}} on BTC in the primary window and {{iv.original.all_fills}} across all archived inverse BTC and ETH fills. The original threshold is {{iv.original.required}}. The available-IV denominators are the same in these two scopes. The amended native-forward comparison gives {{iv.native.agreement}} on the four designated dates and supports the convention. We retain trades independently of whether reported IV agrees.

**B4 · Known-design simulations.** Report the exact interval on the valid simulated panels and distinguish the simulated null from the bootstrap calibrated on the observed BTC panel.

**B5 · Calendar control.** The archived historical schedule has gaps before the original period, and only {{history.atm.n}} near-ATM trades set the early moneyness scale. Both calibrations follow their respective fixed designs.

**B6 · Extra diagnostics.** {{history.stability}}. {{iv.variants}} The narrower common forward support should be read alongside counts from each method’s own support. The point estimates are in `results/{{run.id}}/forward_points/r3_r6.csv`.
