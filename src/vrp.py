"""Variance risk premium on bitcoin (upgrade U6): DVOL-implied variance against realized weekly variance.

For each Wednesday of the original two-year calendar, implied variance is (DVOL / 100)^2 from the daily DVOL
open at 00:00 UTC, known before the 14:00 UTC window. The index level is the Deribit BTC index recorded with the
first BTC trade at or after 14:00 UTC. The realized variance of the following week is 365.25 / 7 times the squared
weekly log change in that index. The premium is implied minus realized variance; its mean gets a Newey-West
standard error. DVOL is a 30-day index, so the horizons differ: under a flat variance term structure the
annualized expectations coincide.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml

from .run_manifest import ROOT, sha256

WEEKS_PER_YEAR = 365.25 / 7


def newey_west_se(x, lags):
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    gamma = [np.dot(x[k:], x[:n - k]) / n for k in range(lags + 1)]
    variance = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    return float(np.sqrt(variance / n))


def weekly_index(cache, start, end):
    table = ds.dataset(cache / "deribit_trades.parquet").to_table(
        columns=["timestamp_utc", "index_price", "currency", "window"],
        filter=(ds.field("currency") == "BTC") & (ds.field("window") == "14-17"))
    frame = table.to_pandas()
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    frame["date"] = frame["timestamp_utc"].dt.tz_convert("UTC").dt.normalize()
    open_ = frame[frame["timestamp_utc"].dt.hour >= 14].sort_values("timestamp_utc").groupby("date").first()
    days = pd.date_range(start, end, freq="7D", tz="UTC")
    return open_.reindex(days)[["timestamp_utc", "index_price"]]


def run(config_path, cache, out, lags=4):
    sample = yaml.safe_load(config_path.read_bytes())["sample"]
    start, end = pd.Timestamp(sample["start_date"]), pd.Timestamp(sample["end_date"])
    if start.day_of_week != 2 or end.day_of_week != 2:
        raise ValueError("The calendar must start and end on Wednesdays")
    index = weekly_index(cache, start, end + pd.Timedelta(days=7))
    dvol = pd.read_parquet(cache / "deribit_dvol.parquet")
    dvol = dvol[dvol["currency"] == "BTC"].set_index(pd.to_datetime(dvol.loc[dvol["currency"] == "BTC", "date"], utc=True))
    rows = []
    for origin, following in zip(index.index[:-1], index.index[1:]):
        level, next_level = index.loc[origin, "index_price"], index.loc[following, "index_price"]
        if origin not in dvol.index or not np.isfinite(level) or not np.isfinite(next_level):
            continue
        implied = (dvol.loc[origin, "open"] / 100) ** 2
        log_return = np.log(next_level / level)
        rows.append(dict(date=origin.date().isoformat(), dvol_open=dvol.loc[origin, "open"], implied_variance=implied,
                         index_start=level, index_end=next_level, log_return=log_return,
                         realized_variance=WEEKS_PER_YEAR * log_return ** 2))
    weeks = pd.DataFrame(rows)
    premium = weeks["implied_variance"] - weeks["realized_variance"]
    se = newey_west_se(premium, lags)
    summary = dict(
        weeks=len(weeks), first=weeks["date"].iloc[0], last=weeks["date"].iloc[-1],
        mean_implied_vol=float(np.sqrt(weeks["implied_variance"].mean())),
        realized_vol=float(np.sqrt(weeks["realized_variance"].mean())),
        mean_premium_variance=float(premium.mean()), newey_west_se=se, newey_west_lags=lags,
        t_stat=float(premium.mean() / se), share_weeks_positive=float((premium > 0).mean()),
        inputs={name: sha256(cache / name) for name in ("deribit_trades.parquet", "deribit_dvol.parquet")}
        | {config_path.relative_to(ROOT).as_posix(): sha256(config_path), "src/vrp.py": sha256(Path(__file__))},
    )
    out.mkdir(parents=True, exist_ok=True)
    weeks.to_csv(out / "vrp_weeks.csv", index=False)
    (out / "vrp_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/vrp")
    args = parser.parse_args(argv)
    summary = run(args.config.resolve(), args.cache.resolve(), args.out_dir.resolve())
    print(json.dumps({key: value for key, value in summary.items() if key != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
