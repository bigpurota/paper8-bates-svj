# Team 12 · Paper 8 · Bates (1996)

Bates uses Deutsche mark option prices to ask whether stochastic variance, jumps, or both can explain the volatility smile. This project reproduces his Fourier pricing benchmark and applies his option-versus-time-series test to Deribit BTC options. The empirical comparison uses a fixed Wednesday window and quarterly maturities. The extensions ask how the smile changes with maturity, what a short futures history can detect, and whether a better pricing model helps a weekly hedge.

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
