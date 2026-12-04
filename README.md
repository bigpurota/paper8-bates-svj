# Team 12 · Paper 8 · Bates (1996)

Bates uses Deutsche mark option prices to ask whether stochastic variance, jumps, or both can explain the volatility smile. This project reproduces his Fourier pricing benchmark and applies his option-versus-time-series test to Deribit BTC options. The empirical design uses fixed intraday Wednesday windows and quarterly maturities. The extensions ask how the smile changes with maturity, what a short futures history can detect, and whether a better pricing model helps a weekly hedge.

## Reproduce

Install `uv`, GNU Make, and TeX Live with XeLaTeX, Beamer, and `latexmk`. Run this command with the archived processed data in `data/cache/`.

```sh
make all
```

The default run ID is `replication`. Set `RUN_ID` to a new name after changing the code or inputs. `make verify RUN_ID=replication` checks both preregistration hashes and the inputs and outputs recorded by that run. `make zip RUN_ID=replication` produces `dist/Team12-Paper8.zip` after verifying all submission stages. Stage-level timings, file hashes, and the seed are in `results/<run_id>/run_manifest.json`.

`make fetch` attempts to acquire and normalize public data from Deribit, FRED, and BIS. Deribit history rolls forward, so use the archived cache for historical reproduction. `make data` audits the archived cache offline. The analysis bounds differ from the acquisition bounds and are recorded in [config.yaml](config.yaml). `make tests`, `make pricing`, and `make timeseries` run the corresponding checks and time-series analyses. After the option fit, `make btc-returns` estimates the weekly model on the matched BTC futures series and the SVJD variance path. `SIM_JOBS` controls simulation workers.

## Paper versus this study

<!-- BEGIN GENERATED COMPARISON -->

The empirical comparison is pending. `make docs` fills this section from `results/<run_id>/paper_vs_us.csv`.

<!-- END GENERATED COMPARISON -->

## Specifications

| Specification | Role |
|---|---|
| BTC, 14:00–17:00 UTC, quarterly options | Primary panel |
| 08:00–11:00 UTC window | Window robustness |
| Nearest futures trade within five minutes | Forward-price robustness |
| ETH with a separately calibrated ATM scale | Market robustness |
| NL-GLS and IV-weighted NL-OLS | Estimator checks |

See the [original specification](docs/preregistration/config.yaml), [reporting rules frozen before the BTC fit](docs/preregistration/config_pre_btc.yaml), [deviation log](DEVIATIONS.md), and [slide plan](docs/presentation/slides_plan.md).

## Forward-price checks

The archive-wide IV reconstruction keeps the original denominator and threshold, including unavailable forward proxies. `make forward-audit` evaluates the amended convention tests on their stated samples. `make sensitivity` compares the original forward, nearest dated futures trades, call–put parity, and a cross-fitted IV-implied forward on separate and common support. See the [preregistered forward amendment](docs/preregistration/forward_amendment.yaml).

`make sims` reproduces the original simulation design. `make constrained-recovery` checks jump-size recovery on independent synthetic panels. After the BTC option fit, `make btc-jump-inference` calibrates the BTC jump test under the fitted continuous-volatility null and profiles the long-run jump share. The comparison reports constrained jump size when the BTC test rejects and the recovery check passes.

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
