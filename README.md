# Team 12 · Paper 8 · Bates (1996)

Bates uses Deutsche mark option prices to ask whether stochastic variance, jumps, or both can explain the volatility smile. This project reproduces his Fourier pricing benchmark and applies his option-versus-time-series test to Deribit BTC options. The empirical design uses fixed intraday Wednesday windows and quarterly maturities. The extensions ask how the smile changes with maturity, what a short futures history can detect, and whether a better pricing model helps a weekly hedge.

## Reproduce

The historical defense can be rebuilt offline from the supplied aggregate tables. With the pinned Python dependencies, GNU Make and TeX Live (XeLaTeX, Beamer and `latexmk`), run `python -m src.build_history_deck`. Use `make historical-zip` to package the source, results and redownload registry. The exact code snapshots used on the servers are in `results/runtime/`. [Historical PDF](results/cuda-btc-historical-20261204/defense/Paper8_Defense.pdf) · [English speech](results/cuda-btc-historical-20261204/defense/SPEECH_EN.md)

To refit the market models, reconstruct the cache on a compute server using the registered requests and archive coverage. Some exchange endpoints have limited historical retention. [Data sources and replay commands](results/historical_sources/README.md) · [Historical run instructions](docs/RUNTIME.md)

For the original two-year design, install `uv` and place the processed two-year cache in `data/cache/`. The cache (about 300 MB; `deribit_trades.parquet` alone is about 250 MB) is not in git and not in the code ZIP, and Deribit's rolling history can no longer return all of its weeks, so it is distributed separately as a data archive. The SHA-256 of every cache file is recorded under `input_sha256` in `results/cuda-btc-comparison-20261204/analysis_manifest.json`; `make data` checks the unpacked files offline.

```sh
make all
```

The default run ID is `replication`. Set `RUN_ID` to a new name after changing the code or inputs. `make verify RUN_ID=replication` checks both preregistration hashes and the inputs and outputs recorded by that run. `make zip RUN_ID=replication` produces `dist/Team12-Paper8.zip` after verifying all submission stages. Stage-level timings, file hashes, and the seed are in `results/<run_id>/run_manifest.json`.

`make fetch` attempts to acquire and normalize public data from Deribit, FRED, and BIS. Deribit history rolls forward, so use the archived cache for historical reproduction. `make data` audits the archived cache offline. The analysis bounds differ from the acquisition bounds and are recorded in [config.yaml](config.yaml). `make tests`, `make pricing`, and `make timeseries` run the corresponding checks and time-series analyses. After the option fit, `make btc-returns` estimates the weekly model on the matched BTC futures series and the SVJD variance path. `SIM_JOBS` controls simulation workers.

## Paper versus this study

<!-- BEGIN GENERATED COMPARISON -->

| Measure | Bates, Deutsche mark | BTC, available history | BTC, original two-year control |
|---|---|---|---|
| Wednesdays with fitted prices | 372 | 117 | 104 |
| Option trades | 19,689 | 50,593 | 45,684 |
| In-sample model order | BS < DV < DVJD < SV < SVJD | BS < DV < SV < DVJD < SVJD | BS < DV < SV < DVJD < SVJD |
| Volatility of variance, options / series | 0.285 / 0.140 | 1.374 / 0.4308 | 1.42 / 0.4348 |
| Option-to-series ratio | 2.04 | 3.19 | 3.27 |
| Equal volatility of variance | joint LR, p < 1e-16 | two-step Wald χ² 93.3, p = 4.6e-22 | two-step Wald χ² 59.7, p = 1.1e-14 |
| Joint SVC restriction (R7) | p < 1e-16 | not calibrated | LR 157.3, bootstrap p = 0.040 |
| Jumps given the restriction (R9) | p < 1e-16 | not calibrated | LR 5,047, bootstrap p = 0.020 |
| Zero jump intensity in options | rejected (joint test) | bootstrap under fitted SV, p ≤ 2/201 | not run |
| No jumps in weekly futures returns | p = 0.117 | LR 3.35, p ≤ 0.31 (105 weeks) | not run |
| Excess kurtosis of weekly returns, all / without largest week | 1.00 / 0.08 | 1.20 / 0.88 | — |
| Table 1 Fourier prices | published | 25/25 within 0.000496 cents | same code |

Why the numbers differ: BTC options are European and coin-settled, while Bates used American PHLX options on the mark; bitcoin variance is far higher and more persistent; we fit by concentrated NL-OLS where Bates used NL-GLS; the main fit uses quarterly expiries, while the maturity study (U1) uses every listed expiry instead of two bins; and forwards come from the index and dated futures within the same Wednesday window. The qualitative result reproduces: options need a far more volatile variance than their own weekly series shows, and a weekly return series cannot detect option-sized jumps.

Jump size is not reported: constrained recovery failed in known-truth simulations. On the reproduced two-year control, Bates's joint SVC restriction gives LR 157.3; 0 of 192 converged draws simulated under SVC reach it, and the 7 non-converged draws count against the null, so bootstrap p = 0.040. Given that restriction, jumps are still needed: the SVJDC-versus-SVC LR is 5,047, 0 of 196 converged null draws reach it and 3 failed draws count against the null, so bootstrap p = 0.020. See DEVIATIONS.md. [Server comparison R1–R11, Russian notes](results/cuda-btc-historical-20261204/paper_vs_us.md) · [Defense slides](results/cuda-btc-historical-20261204/defense/Paper8_Defense.pdf) · [Speaker notes](results/cuda-btc-historical-20261204/defense/SPEECH_EN.md)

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
