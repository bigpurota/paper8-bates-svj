# Historical Deribit source registry

The frozen calendar covers 523 Wednesdays from 30 November 2016 through 2 December 2026. Each currency and instrument group has two three-hour windows. All times are UTC.

`download_requests.jsonl.gz` lists public URLs, expected file paths relative to `data/`, and archived SHA-256 digests. The registry contains no option or futures tape. Rebuild it on the data server after acquisition with `python -m src.history_receipt`. Read it with `gzip -dc download_requests.jsonl.gz`.

| Source | Server-side acquisition | Reproduction detail |
|---|---|---|
| Hoang and Baur, University of Western Australia | Download the RDS from its public URL in the registry into `data/raw/uwa/` and write its SHA-256 to `Deribit_BTC_option_all.rds.sha256`. Compare it with the original digest in the registry before loading it. | The original exchange IDs and execution prices are in the RDS. The published companion CSV has author-computed IVs. [Deposit and attribution](https://doi.org/10.26182/5eabbcb4fbf28) |
| Deribit historical API | `python -m src.data_deribit --start 2024-11-20 --end 2026-12-02 --dvol-end 2026-12-03 --count 10000 all` | Historical trade requests use inclusive millisecond boundaries and deduplicate fills by ID. The exchange may revise available periods. Deribit JSON-RPC response timing fields can also change the raw response hash when the fills agree. [Deribit historical API](https://statics.deribit.com/files/DeribitInstitutionalSetupGuide.pdf#page=32) |
| Tardis, Deribit WebSocket archive | `python -m src.history_replay --end 2026-12-02` | Only a month's first UTC date can be replayed publicly. The collector reconstructs both trading windows when that date is a Wednesday. The replay stores exchange execution time alongside source slice metadata. [Tardis coverage](https://docs.tardis.dev/historical-data-details/deribit) |
| Deribit native forward audit | `python -m src.data_tardis --day 2025-01-01 --day 2025-10-01 --day 2026-04-01 --day 2026-07-01` | After normalizing the official cache, use the actual archive provenance for each date. The registry lists the exact trades or ticker subscriptions used in the original run. |
| FRED | `python -m src.data_fred` | The panel uses the last available DTB3 observation before a trading day. Later responses may contain revisions or additional observations. |

`src.history_coverage` records exact-window request outcomes, including errors and empty responses. The dated `archive_windows.csv` distinguishes those outcomes from verified observations. Build the combined cache and run the forward audit with the frozen configuration using `src.history_pipeline`. Use `python -m src.history_summary --out results/historical_sources/panels` to regenerate the empirical coverage tables and figure.

The UWA CSV descriptive table covers rows published in that file in either Wednesday window. Panel tables use the original RDS when available, apply the study filters, and count BTC and ETH separately. A year with observed options can have zero eligible observations under a particular forward specification. The metadata alongside each panel table identifies the cache used, its coverage status and the configuration hash.
