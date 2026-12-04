---
title: "Paper 8 · текст доклада (шаблон)"
subtitle: "Bates (1996), Jumps and Stochastic Volatility · RFS 9(1) · 15 минут + 10 минут вопросов"
---

# Как пользоваться

- **Говорить** — английский текст для доклада. **Смысл** — то же по-русски, чтобы запомнить мысль, а не слова. **Показать** — на что указать на слайде.
- `{{key}}` — число из наших результатов. `src/build_docs.py` подставляет их из `results/` и пишет готовый текст в `impl/slides/SPEECH.md`. Руками числа не вписывать.
- Там, где результат может пойти по-разному, даны **вариант A** (как у Bates: SV неправдоподобна, нужны скачки) и **вариант B** (на BTC волатильная волатильность правдоподобна). `build_docs.py` выбирает вариант по правилу, записанному рядом. Правило фиксируется до прогона на реальных данных.
- Темп ~140 слов в минуту. Время в скобках — план, сумма 14:30.

---

## Слайд 1 · Title (0:15)

**Говорить:** We are Team 12, presenting Paper 8: David Bates, “Jumps and Stochastic Volatility”, Review of Financial Studies, 1996. Bates asks why Deutsche mark options price the tails higher than Black–Scholes allows. We rebuilt his method from scratch and took it to bitcoin options.

*Смысл:* Кто мы, какая статья, что сделали своими руками.
*Показать:* —

## Слайд 2 · What breaks: one σ cannot fit every strike (0:50)

**Говорить:** Black–Scholes has one volatility for every strike. If that were true, this curve would be a flat line. It is not: options far from the money are more expensive than one sigma allows. On this Wednesday the bitcoin smile implies excess kurtosis of {{us.smile.kurt_example}}. In Bates’ data, Deutsche mark options in the 1980s, it is the same picture. The smile points to two candidate failures of Black–Scholes: constant volatility and a continuous price path. The question of the paper is which of the two draws the smile.

*Смысл:* Улыбка = толстые хвосты. Ломаются два допущения BS: постоянная σ и непрерывная траектория. Вопрос: какое из двух рисует улыбку.
*Показать:* Горизонтальную пунктирную линию «one σ» и крылья улыбки.

## Слайд 3 · Two suspects and a test (0:55)

**Говорить:** There are two suspects. Volatility itself can be random, as in Heston: the smile then grows with maturity, because volatility has time to wander. Or the price can jump, as in Merton: then the smile is strongest at short maturities and fades with the horizon. Bates nests both and adds a second test: the volatility parameters that option prices need must agree with how implied variance actually moves over time. In one sentence: Bates claims the smile reflects fears of rare large jumps, because the stochastic-volatility model needs a volatility of variance twice what the time series shows. The weakest step is that this rests on two maturities and on a time series with little power. We test both.

*Смысл:* SV → эффект растёт со срочностью; скачки → убывает. Плюс дисциплина временного ряда. Тезис и слабое место.
*Показать:* Две стрелки на схеме профиля по срочности.

## Слайд 4 · The model nests both (1:30)

**Говорить:** This is the model. The exchange rate, or in our case bitcoin, has a diffusion part with random variance V, and a jump part: with intensity lambda star, the price jumps by a random percentage with mean k-bar and dispersion delta. Variance V mean-reverts at speed beta star and has its own volatility, sigma-v, correlated with the price. Switching pieces off gives a ladder of models. Black–Scholes keeps only a daily volatility. DV lets the term structure of volatility slope. DVJD adds jumps. SV is Heston. SVJD has everything. Stars mark risk-neutral parameters: they come from option prices, not from the history of the rate. Prices follow from the characteristic function, by Fourier inversion — the method Heston introduced, extended by Bates to jumps.

*Смысл:* Одна формула. Лестница подмоделей. Звёздочки = риск-нейтральные параметры. Цена — через характеристическую функцию.
*Показать:* Лестницу BS → … → SVJD.

## Слайд 5 · How Bates tests it — and our check of the engine (1:30)

**Говорить:** The estimation is a panel. Every Wednesday morning has its own variance V_t; the structural parameters are common to all Wednesdays. Bates fits 19,689 option trades from 372 Wednesdays by nonlinear generalized least squares. Then comes the key test: take the series of V_t estimated from options and ask whether it moves the way the option parameters say it should. If option prices need a volatility of variance that the variance series does not have, the model is fitting the smile with something that is not there. Before using real data we checked our engine twice. First, our pricer reproduces all 25 prices of the paper’s Table 1, with a maximum error of {{us.table1.maxdiff}} cents. Second, on simulated data with known jumps, our pipeline rejects the stochastic-volatility-only model in {{us.sims.J.reject_svc}} of runs, and on data without jumps it rejects it in {{us.sims.SV.size}}. The nominal size is five percent.

*Смысл:* V_t на каждую среду, θ общие. Ключевой тест — согласованность с рядом {V_t}. Наш прайсер точно повторяет Table 1; на симуляциях конвейер различает гипотезы.
*Показать:* Штамп «25/25» и две доли из симуляций.

## Слайд 6 · Bates’ answer on the mark (0:50)

**Говорить:** Bates’ answer. To draw the smile, the stochastic-volatility model needs a volatility of variance of 0.285. The time series of the same implied variances shows 0.140, half as much. Forcing the two to agree is rejected with a p-value below ten to the minus sixteen. With the constraint imposed, the smile is explained by rare large jumps: about one every two years, with a standard deviation of 7.6 percent. In the data there was exactly one such jump: the mark rose about 8 percent in the week of the Plaza Agreement in September 1985.

*Смысл:* 0.285 против 0.140; ограничение отвергнуто; скачки ~раз в 2 года, δ ≈ 7.6%; Плаза — единственный наблюдённый скачок.
*Показать:* Две цифры σ_v рядом.

## Слайд 7 · Our replication next to the paper (1:30)

**Говорить:** This is the paper’s key figure next to ours, on the same axes. The horizontal axis is variance relative to its mean. The line is the distribution of variance that the option parameters imply; the bars are what the variance series actually did. In Bates’ data, the option parameters imply variance piling up near zero, which never happens. On bitcoin, {{us.n_wednesdays}} Wednesdays and {{us.n_trades}} option trades from {{us.period}}, the stochastic-volatility model needs a volatility of variance of {{us.sv.sigma_v_options}}, while the series shows {{us.sv.sigma_v_series}}, a ratio of {{us.sv.ratio}}.

**Вариант A** (правило: ratio > 1.5 и p_SVC < 0.01) — **Говорить:** So the same story holds on bitcoin: volatile volatility alone cannot draw the smile without contradicting the time series, and the constraint is rejected with p = {{us.lr.svc.p}}. With jumps, the constrained model needs jumps of {{us.svjdc.delta}} about {{us.svjdc.lam}} times a year.

**Вариант B** (иначе) — **Говорить:** For bitcoin, the ratio and the constraint test do not jointly meet our criterion for carrying over Bates’ result. The constraint test gives p = {{us.lr.svc.p}}.

*Смысл:* Рисунок 3 статьи и наш. Отношение σ_v опционы/ряд. Вариант A — тот же вывод; вариант B — на BTC SV правдоподобна.
*Показать:* Где гамма-линия расходится с гистограммой у нуля.

## Слайд 8 · Paper vs us (1:10)

**Говорить:** The full comparison. Table 1 we reproduce exactly. The ranking of models by fit, {{us.lnL.ranking_text}}, {{us.lnL.ranking_match}} the paper. Volatility of variance, options against series: {{us.sv.ratio}} against 2.0 in the paper. Parameter stability across half-years is {{us.stability.verdict}}, p = {{us.stability.p}}, and compare that result with the paper. The test for whether implied variance contains information gives p = {{us.cv1.p}} against 0.001. Where we differ, the reasons are the market and the sample: bitcoin trades around the clock, its options are European rather than American, and we have {{us.n_wednesdays}} Wednesdays rather than 372.

*Смысл:* Что совпало, что нет и почему.
*Показать:* Колонку «match».

## Слайд 9 · Can a time series see the jumps? (0:50)

**Говорить:** Now our first upgrade. In Bates’ futures data, excess kurtosis falls from 1.00 to 0.08 once the single Plaza week is removed. In bitcoin, removing the largest week, {{us.t7.outlier_week}}, {{us.t7.outlier_ret}}, moves kurtosis from {{us.t7.kurt_all}} to {{us.t7.kurt_ex}}. Bates writes that time series have a fundamental lack of power. We measured it: with jumps of the size options imply, a test on 385 weeks detects them only {{us.power.T385}} of the time, and on our {{us.n_weeks_ts}} weeks {{us.power.Tours}}. It takes about {{us.power.years80}} years of weekly data to reach 80 percent power.

*Смысл:* Эксцесс держится на одной неделе. Мощность теста на скачки по ряду мала — посчитали, сколько лет нужно.
*Показать:* Кривую мощности и линию 80%.

## Слайд 10 · Which maturity profile does bitcoin show? (0:40)

**Говорить:** Bates separates the two suspects with only two maturities. Bitcoin options trade from one day to a year, so we can draw the whole profile. Model-free excess kurtosis {{us.u1.profile_text}} with maturity. The fitted {{us.u1.closer_model}} model matches this profile more closely, with an error of {{us.u1.err_best}} against {{us.u1.err_other}}.

*Смысл:* Наш тест идентифицирующего допущения на десятках срочностей. Какая модель ближе к профилю.
*Показать:* Короткий конец кривой.

## Слайд 11 · The price model is not the hedge model (1:00)

**Говорить:** The lecture asks what follows for the hedge. Bates does not say, so we checked. One week out of sample, {{us.u2.best_price_model}} prices best: {{us.u2.rmse_best}} ticks against {{us.u2.rmse_bs}} for Black–Scholes. For a weekly delta hedge with futures, the smallest hedging error comes from {{us.u2.best_hedge_model}}. {{us.u2.same_or_not_sentence}} A jump is a hole in the hedge: no delta covers it, so a better price does not buy a better hedge.

*Смысл:* Цена ≠ хедж (как у Bakshi–Cao–Chen). Скачок — дыра в хедже.
*Показать:* Два ряда столбиков.

## Слайд 12 · Critique (1:00)

**Говорить:** Four weaknesses. First, two maturities are a thin basis for telling volatility from jumps; our profile tests that. Second, options give the risk-neutral jump frequency. One observed jump cannot separate a jump risk premium from a peso problem, and the Plaza jump was a scheduled meeting, not a random surprise. Third, the p-values below ten to the minus sixteen come from nearly twenty thousand correlated trades, and the no-jump hypothesis sits on the boundary of the parameter space, where the usual chi-squared test is wrong. Fourth, the parameters are unstable across subsamples, which the author himself calls the main issue. And as the lecture warns, this is a currency: the conclusion needs other papers before it is carried to an equity index.

*Смысл:* Две срочности; λ* ≠ λ и Плаза — запланированное событие; p-value переоценены, тест на границе; нестабильность; валюта ≠ индекс.
*Показать:* —

## Слайд 13 · Could this be overfitted? (1:00)

**Говорить:** Nested models always fit better in sample, so a better log-likelihood alone proves little. Bates guards against this with the time-series test and with subsamples. We added four checks. Simulations with known truth: on data without jumps, our pipeline finds significant jumps in {{us.sims.SV.false_jump}} of runs. Out of sample, the gain of the jump model over stochastic volatility {{us.u2.oos_gain_sentence}}. The specification — window, maturities, moneyness bins, estimator — was fixed and committed before we touched the bitcoin data. And for the jump test we use the correct boundary distribution and bootstrap p-values.

*Смысл:* Вложенные модели всегда лучше in-sample. Наши проверки: симуляции, вне выборки, предрегистрация, правильные p-value на границе.
*Показать:* Четыре пункта «us».

## Слайд 14 · Next steps and the answer (1:30)

**Говорить:** With three more months we would do three things. Fit a two-factor volatility model, which Bates himself proposes to fix the term structure. Replace normal jumps with Kou’s asymmetric jumps. And take the same test to index and currency options, where Pan and Broadie, Chernov and Johannes estimate jump risk premia directly. Our answer to the paper’s question: {{us.answer_sentence}} The question for the hedge is different: a model can price the smile and still leave the jump unhedged. Thank you.

*Смысл:* Next steps; ответ одной фразой; про хедж отдельно.
*Показать:* —

---

## Правило выбора ответа для слайда 14 (`us.answer_sentence`)

- **Вариант A:** «On bitcoin, as on the mark, volatile volatility alone cannot draw the smile without contradicting the time series; rare large jumps can, while the power analysis shows how much evidence a short price history can provide.»
- **Вариант B:** «For bitcoin, the ratio and constraint test do not jointly support Bates’ time-series argument for jumps under our preregistered criterion.»

Правило (фиксируется в `config.yaml` до прогона): A, если `sv.ratio > 1.5` и `p_SVC < 0.01`; иначе B.

---

## Распределение по докладчикам (заполнить в `slides/ROLES.md`)

| Блок | Слайды | Время | Докладчик |
|---|---|---|---|
| Problem | 1–3 | 2:00 | |
| Method | 4–5 | 3:00 | |
| Results | 6–8 | 3:30 | |
| Upgrades | 9–11 | 2:30 | |
| Critique + overfitting | 12–13 | 2:00 | |
| Next steps | 14 | 1:30 | |

Если докладчиков двое: первый — 1–7, второй — 8–14.
