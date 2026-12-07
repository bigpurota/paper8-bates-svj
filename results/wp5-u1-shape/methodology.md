# U1. BTC option moments by time to expiry

The archive contains 325,453 inverse BTC option trades in 1,860 Wednesday–expiry cells within the historical WP4 window. The strip requirements retain 965 cells spanning 372 calendar expiries and 148 Wednesdays, from 0.653 to 358.700 days to expiry. Of these, 618 cells are nonquarterly. The historical SV and SVJD variance paths are both available for 915 cells across 114 Wednesdays. The same-expiry futures basis supplies 792 of these forwards. Cash put-call parity supplies the other 123.

The calculation recomputes Black IV from trade premiums and fits a shape-preserving cubic interpolator to median IV by strike and side. It integrates OTM put and call prices over the observed strikes to replicate raw log-forward return moments. The same strike limits apply to theoretical SV and SVJD prices. The separately reported full cumulants cover the full model distributions. A second market calculation extends the endpoint IVs into the wings and shows the effect of this tail assumption. [Bakshi, Kapadia and Madan, 2003](https://doi.org/10.1093/rfs/16.1.0101)

On the common sample, median excess kurtosis for the 0–2 day strips is 3.20 in the market, 0.017 under SV and 5.84 under SVJD. At 7–30 days it is 2.18, 0.21 and 1.04. SVJD has lower cell-level mean absolute excess-kurtosis error in each band above seven days. The two-day ranking changes after repairing call-price convexity. Only 95 of the 915 baseline interpolations pass the strict call-price shape check. The repair restricts call slopes to the convex, monotone range within observed strikes and leaves the original estimates in the CSV. The shape repair was added after inspecting the original diagnostic.

Execution prices enter at different times within 14:00–17:00 UTC. Missing archives, thin wings, trade-price noise and fallback parity affect the observed support. Market strips and model cumulants describe different strike coverage, especially at short maturities. WP4 fit the SV and SVJD parameters to the quarterly sample. Its SVJD mean-reversion coefficient is at the lower bound. The maturity comparisons are descriptive and carry no separate test of jump presence or calibrated jump size.

`maturity_coverage.csv` and `maturity_profile.csv` contain the aggregate results. `expiry_coverage.csv` and `expiry_moments.csv` show the day-by-expiry inputs to those summaries. `u1_manifest.json` verifies the archive, WP4 files, code and outputs. The run command from a repository checkout is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.moments \
  --cache data/cache/historical \
  --config docs/preregistration/config_historical.yaml \
  --analysis-dir results/cuda-btc-historical-20261204 \
  --out-dir results/wp5-u1-shape
```
