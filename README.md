# Team 12 · Paper 8 · Bates (1996)

Andrey Tsember, Sofya Shapovalova, Ksenia Stepanova, Marat Bineman, Alexia Fox · [Slides (PDF)](results/cuda-btc-historical-20261204/defense/Paper8_Defense.pdf) · [Speaker notes](results/cuda-btc-historical-20261204/defense/SPEECH_EN.md) · [Q&A](results/cuda-btc-historical-20261204/defense/QA_EN.md)

Bates uses Deutsche mark option prices to ask whether stochastic variance, jumps, or both can explain the volatility smile. This project reproduces his Fourier pricing benchmark and applies his option-versus-time-series test to Deribit BTC options. The empirical design uses fixed intraday Wednesday windows and quarterly maturities. The extensions ask how the smile changes with maturity, what a short futures history can detect, and whether a better pricing model helps a weekly hedge.

## Reproduce

The historical defense can be rebuilt offline from the supplied aggregate tables. With the pinned Python dependencies, GNU Make and TeX Live (XeLaTeX, Beamer and `latexmk`), run `python -m src.build_history_deck`. Use `make historical-zip` to package the source, results and redownload registry. The exact code snapshots used on the servers are in `results/runtime/`. [Historical PDF](results/cuda-btc-historical-20261204/defense/Paper8_Defense.pdf) · [English speech](results/cuda-btc-historical-20261204/defense/SPEECH_EN.md)

To refit the market models, reconstruct the cache on a compute server using the registered requests and archive coverage. Some exchange endpoints have limited historical retention. [Data sources and replay commands](results/historical_sources/README.md) · [Historical run instructions](docs/RUNTIME.md)

For the original two-year design, install `uv` and place the processed two-year cache in `data/cache/`. The cache (about 300 MB; `deribit_trades.parquet` alone is about 250 MB) is not in git and not in the code ZIP, and Deribit's rolling history can no longer return all of its weeks, so it is distributed separately as the archive `paper8-data-cache-2024-11-20_2026-12-02.tar` (SHA-256 `4f865de29db407252d78ea895121b96b48534172028616fffd3ca736deea242e`). The companion file `paper8-data-cache.SHA256SUMS` lists the SHA-256 of each cache file; the same hashes are recorded under `input_sha256` in `results/cuda-btc-comparison-20261204/analysis_manifest.json`. The archive contains row-level Deribit trades and Tardis.dev-derived tickers, whose redistribution terms we have not cleared, so it is not published here; course staff can request it from the team. Without it, `src.data_deribit` and `src.data_tardis` rebuild the cache only for weeks the sources still serve. Unpack it into the repository root (it creates `data/cache/`), then run the available two-year analysis stages.

```sh
make data forward-audit tests pricing timeseries sims constrained-recovery \
  run btc-jump-inference btc-returns sensitivity
```

The legacy `make all` and `make zip` workflows require the combined `src/upgrades.py` runner, which is absent from this checkout. The default run ID is `replication`. Set `RUN_ID` to a new name after changing the code or inputs. `make verify RUN_ID=replication` checks both preregistration hashes and the recorded inputs and outputs. Stage-level timings, file hashes, and the seed are in `results/<run_id>/run_manifest.json`.

`make fetch` attempts to acquire and normalize public data from Deribit, FRED, and BIS. Deribit history rolls forward, so use the archived cache for historical reproduction. `make data` audits the archived cache offline. The analysis bounds differ from the acquisition bounds and are recorded in [config.yaml](config.yaml). `make tests`, `make pricing`, and `make timeseries` run the corresponding checks and time-series analyses. After the option fit, `make btc-returns` estimates the weekly model on the matched BTC futures series and the SVJD variance path. `SIM_JOBS` controls simulation workers.

## Paper versus this study

<!-- BEGIN GENERATED COMPARISON -->

| Measure | Bates, Deutsche mark | BTC, available history | BTC, original two-year control |
|---|---|---|---|
| Wednesdays with fitted prices | 372 | 117 | 104 |
| Wednesdays shared with the historical panel | — | — | all 104 (47,801 of 50,593 historical trades, 94.5%) |
| Option trades | 19,689 | 50,593 | 45,684 |
| In-sample model order | BS < DV < DVJD < SV < SVJD | BS < DV < SV < DVJD < SVJD | BS < DV < SV < DVJD < SVJD |
| Volatility of variance, options / series | 0.285 / 0.140 | 1.374 / 0.4308 | 1.42 / 0.4348 |
| Option-to-series ratio | 2.04 | 3.19 | 3.27 |
| SV half-lives, months, options / series | 6.4 / 2.3 | 20.04 / 10.10 | 8.63 / 1.91 |
| Equal volatility of variance | joint LR, p < 1e-16 | two-step Wald χ² 93.3 (z = 9.7), p < 0.001 | two-step Wald χ² 59.7 (z = 7.7), p < 0.001 |
| Joint SVC restriction (R7) | p < 1e-16 | not calibrated | LR 157.3, bootstrap p = 0.040 (floor 8/200; rejects at 5% but not at the preregistered 1% criterion) |
| Jumps given the restriction (R9) | p < 1e-16 | not calibrated | LR 5,047, bootstrap p = 0.020 |
| Zero jump intensity in options | rejected (joint test) | bootstrap under fitted SV, conditional p ≤ 2/201 | not run |
| No jumps in weekly futures returns | p = 0.343 (SVJD variance), 0.117 (SVJDC) | LR 3.35, p ≤ 0.31 (105 weeks, 2024-11-27 to 2026-12-02) | not run |
| Option variance informative in weekly returns (cv1 = 0) | cv1 = 0.61, p = 0.001 | fitted cv1 = 0: LR 0.00, p = 1.00; the weekly test is effectively constant-variance | not run |
| SVJD residual SD | about 2–12 ticks (NL-GLS) | 7.799–67.53 ticks | — |
| Half-year parameter stability | rejected, p < 1e-16 | registered test incomplete; 4 complete halves 2025-H1 to 2026-H2: σv χ²(3) = 13.3, p = 0.004, β* χ²(3) = 28.8, p < 0.001 | shares those halves |
| Excess kurtosis of weekly returns, all / without largest week | 1.00 / 0.08 | 1.20 / 0.88 | — |
| Table 1 Fourier prices | published | 25/25 within 0.000496 cents | same code |

Why the numbers differ: BTC options are European and coin-settled, while Bates used American PHLX options on the mark; bitcoin variance is far higher, and its persistence is imprecisely estimated and depends on the sample (SV half-lives 20.04 and 10.10 months historically, 8.63 and 1.91 on the two-year control); we fit by concentrated NL-OLS where Bates used NL-GLS; the main fit uses quarterly expiries, while the maturity study (U1) uses every listed expiry instead of two bins; and forwards come from the index and dated futures within the same Wednesday window. The qualitative result reproduces: options need a far more volatile variance than their own weekly series shows. Neither weekly futures series rejects no jumps (DM p = 0.117, BTC p ≤ 0.31). A simulation of the fixed-mark, known-variance test at Bates's DM parameters gives 54.4% power at 104 weeks and 90.4% at 385, Bates's sample length, an upper bound; power at BTC variance and jump scale was not simulated. The two-year control shares all its Wednesdays with the historical panel, so it is a sensitivity check, not independent confirmation.

Main deviations (details and dates in DEVIATIONS.md):

- The historical panel reports the two-step Wald test of equal volatility of variance; the joint R7 and R9 tests are calibrated only on the two-year control.
- Estimation is concentrated NL-OLS (NL-GLS and IV weights are robustness fits on the control, slide B7).
- The forward is the Deribit index times the median futures basis; three alternative forwards are reported (B6, B6c).
- BTC jump size is not reported, because the constrained model fails the known-truth size check.
- The BTC jump-presence bound and the R7 calibration were completed after the compute servers were released; the jump bound is conditional on the unrun stock reducer.
- Post-hoc additions after the data: the half-year Wald on complete halves, the U1 band t-statistics, the panel overlap count and the U2 date ranges.
- Specifications fitted with the option models: 21 distinct panel designs (calendar, currency, window, forward, support and estimator), 8 on the historical calendar and 13 on the two-year control; they are listed under Specifications below.

Constrained BTC jump size remains unidentified: with no jumps in the simulated truth, the constrained model still reports sizeable jumps in 72/98 panels (limit 20%), although it recovers jump intensity and size in 20/20 and 20/20 panels with jumps. On the reproduced two-year control, Bates's joint SVC restriction gives LR 157.3; 0 of 192 converged draws simulated under SVC reach it, and the 7 non-converged draws count against the null, so bootstrap p = 0.040. That rejects at 5% but not at our preregistered 1% criterion for the joint test. With 7 failed draws counted against the null, 8/200 = 0.040 is the smallest p this run could give. Given that restriction, jumps are still needed: the SVJDC-versus-SVC LR is 5,047, 0 of 196 converged null draws reach it and 3 failed draws count against the null, so bootstrap p = 0.020. See DEVIATIONS.md. [Original server comparison, Russian, 4 December (R7, R9 and R12–R14 were completed later and appear above)](results/cuda-btc-historical-20261204/paper_vs_us.md) · [Defense slides](results/cuda-btc-historical-20261204/defense/Paper8_Defense.pdf) · [Speaker notes](results/cuda-btc-historical-20261204/defense/SPEECH_EN.md) · [Q&A](results/cuda-btc-historical-20261204/defense/QA_EN.md)

<!-- END GENERATED COMPARISON -->

## Specifications

| Specification | Role | Status |
|---|---|---|
| BTC, 14:00–17:00 UTC, quarterly options | Primary panel | Fitted on the historical and the two-year calendars |
| 08:00–11:00 UTC window | Window robustness | R3–R6 point estimates for BTC and ETH on the two-year calendar (`spec_points`, slide B6b) |
| Nearest futures within five minutes, call–put parity, cross-fitted IV forward | Forward-price robustness | R3–R6 point estimates on own and shared support (historical); joint SVC test R7 for all eight forward/support cases on the two-year control (slide B6c); R9 for the primary forward |
| ETH with a separately calibrated ATM scale | Market robustness | R3–R6 point estimates on the two-year calendar (`spec_points`, slide B6b) |
| NL-GLS and IV-weighted NL-OLS | Estimator checks | SV and SVJD point estimates on the two-year control (`estimator_comparison`, slide B7) |

See the [original specification](docs/preregistration/config.yaml), [reporting rules frozen before the BTC fit](docs/preregistration/config_pre_btc.yaml), [deviation log](DEVIATIONS.md), and [slide plan](docs/presentation/slides_plan.md).

## Forward-price checks

The archive-wide IV reconstruction keeps the original denominator and threshold, including unavailable forward proxies. `make forward-audit` evaluates the amended convention tests on their stated samples. `make sensitivity` compares the original forward, nearest dated futures trades, call–put parity, and a cross-fitted IV-implied forward on separate and common support. See the [preregistered forward amendment](docs/preregistration/forward_amendment.yaml).

`make sims` reproduces the original simulation design. `make constrained-recovery` checks jump-size recovery on independent synthetic panels. After the BTC option fit, `make btc-jump-inference` calibrates the BTC jump test under the fitted continuous-volatility null and profiles the long-run jump share. The comparison reports constrained jump size when the BTC test rejects and the recovery check passes.

The servers were released before two final steps ran, so they were completed locally from archived outputs. `python -m src.btc_jump_null_archive --part-dir PART` checks the saved 200 null draws of the historical jump test against the frozen point, panel and observed fits and recomputes its conditional p-value bound. `python -m src.r7_calibration --config config.yaml --cache data/cache --analysis-dir results/cuda-btc-comparison-20261204 --out-dir results/cuda-btc-comparison-20261204/r7_calibration --workers 8` calibrates the joint SVC test on the two-year control after `python -m src.data_deribit --start 2024-11-20 --end 2026-12-02 --dvol-end 2026-12-03 --count 10000 all` and the same command with `cache` rebuild its trade cache (reproduced byte for byte on 7 December 2026, while Deribit still served the first Wednesday); the cache hashes are checked against that run. Both choices are dated in [DEVIATIONS.md](DEVIATIONS.md). `python -m src.build_history_deck` then rebuilds the slides, the speech, the Q&A sheet and the comparison table above.

## Historical sample

The post-request historical design uses the calendar from 2016-11-30 to 2026-12-02 and a separate results directory. The [historical freeze](docs/preregistration/config_historical.yaml) records the source for the calendar start. Coverage is assessed separately for each window. The last Wednesday of the first calendar half, 2021-11-24, sets the ATM calibration cutoff.

On a time-limited server, set `PAPER8_STOP_AT` to the ISO deadline including its UTC offset. The launcher leaves the last 15 minutes for copying results and shutting down the server. It first builds the cache from archived inputs and audits the convention before starting fits.

```sh
python -m src.history_pipeline --run-id btc_historical_v1 --stop-at "$PAPER8_STOP_AT" --reserve-minutes 15 --jobs 4
```

Pass `--unavailable-evidence PATH` when source limitations are documented. Use `--stages audit` to build the cache and audit only, or list the empirical stages in the order needed. `jump-null` runs all registered null replicates and defers confidence intervals for nonzero jump shares to `jump`. Pass `--comparison-run-id ID` and include `comparison` after `analysis` to run the original two-year calendar after the historical fit. The launcher creates separate archives of aggregate results after each successful analysis. To resume an unchanged cache, add `--reuse-cache`. The launcher records stage outcomes in `history_pipeline.json` and writes each stage log under `logs/` in the run directory.

Run the following commands from this directory with the project's Python environment active. Set `RUN_ID` to a new name. `SIMULATIONS` points to the verified original two-year simulation results. Those simulations validate the estimator under the original known design.

```sh
CONFIG=docs/preregistration/config_historical.yaml
CACHE=data/cache/historical
RUN_ID=btc_historical_v1
OUT=results/$RUN_ID
SIMULATIONS=results/btc_20261204/simulations
python -m src.forward_audit --config "$CONFIG" --cache "$CACHE" --out-dir "$OUT/forward_audit"
python -m src.run_analysis --config "$CONFIG" --cache "$CACHE" --out-dir "$OUT" --simulations-dir "$SIMULATIONS" --jobs 4
python -m src.btc_jump_inference --config "$CONFIG" --cache "$CACHE" --analysis-dir "$OUT" --out-dir "$OUT/btc_jump_inference" --simulations-dir "$SIMULATIONS" --jobs 4
python -m src.forward_sensitivity --config "$CONFIG" --cache "$CACHE" --analysis-dir "$OUT" --out-dir "$OUT/forward_sensitivity" --simulations-dir "$SIMULATIONS" --jobs 4
```

`archive_windows.csv` identifies source limits, unresolved windows, archived empty windows, and replay sequence gaps. `historical_fields_by_year.csv` reports the availability of published IV and forward evidence by year. The audit accepts source limitations recorded in `historical_availability.json` and still requires a positive convention decision. Use `--allow-partial` with a separate audit directory to inspect unresolved coverage while collection is ongoing. The original two-year run remains the comparison and uses the `make` workflow above.
