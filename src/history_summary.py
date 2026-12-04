"""Summarise observed and priceable historical Wednesday trades by year."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from .analysis_panel import load_analysis_panel
from .forward_sensitivity import AMENDMENT, PRIMARY, build_panels
from .historical_design import HISTORICAL_CONFIG, AVAILABILITY_FILE


def describe(cache, config, out):
    coverage = json.loads((cache / AVAILABILITY_FILE).read_bytes())
    cohorts = []
    methods = build_panels(yaml.safe_load(config.read_text()), config, cache, yaml.safe_load(AMENDMENT.read_text()))
    common = set.intersection(*(set(model.panel.trade_id) for model in methods.values()))
    by_forward = []
    for method, model in methods.items():
        for year in sorted(model.coverage.date.dt.year.unique()):
            full = model.panel.loc[model.panel.date.dt.year.eq(year)]
            same = full.loc[full.trade_id.isin(common)]
            by_forward.append(dict(year=year, forward=method, eligible_options=len(full),
                                   eligible_wednesdays=full.date.nunique(), common_options=len(same),
                                   common_wednesdays=same.date.nunique()))
    for currency in ("BTC", "ETH"):
        for window in ("primary", "robustness"):
            result = (methods[PRIMARY] if (currency, window) == ("BTC", "primary")
                      else load_analysis_panel(cache, config, currency=currency, window=window))
            daily = result.coverage.set_index("date")
            panel = result.panel
            for year, group in daily.groupby(daily.index.year):
                matched = panel[panel.date.dt.year.eq(year)]
                cohorts.append(dict(year=year, currency=currency, window=window, calendar_wednesdays=len(group),
                                    observed_wednesdays=int(group.n_options_in_window.gt(0).sum()),
                                    eligible_wednesdays=int(group.n_retained.gt(0).sum()),
                                    observed_options=int(group.n_options_in_window.sum()),
                                    eligible_options=len(matched), first_eligible_utc=matched.timestamp_utc.min(),
                                    last_eligible_utc=matched.timestamp_utc.max(),
                                    median_eligible_premium=matched.price.median(),
                                    premium_currency=currency))
    summary = pd.DataFrame(cohorts)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as directory:
        temp = Path(directory)
        pd.DataFrame(by_forward).to_csv(temp / "annual_forward_coverage.csv", index=False)
        summary.to_csv(temp / "annual_option_panels.csv", index=False)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.2, 5.2), layout="constrained")
        for ax, currency in zip(axes, ("BTC", "ETH")):
            data = summary.query("window == 'primary' and currency == @currency")
            ax.bar(data.year, data.observed_wednesdays, color="#a6c1d9", label="Observed option trades")
            ax.bar(data.year, data.eligible_wednesdays, color="#164c74", width=.52, label="Eligible for basis-forward fit")
            ax.plot(data.year, data.calendar_wednesdays, ".", color="#222", label="Scheduled Wednesdays")
            ax.set(ylim=(0, 60), ylabel=f"{currency} Wednesdays", yticks=[0, 13, 26, 39, 52])
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].legend(ncol=3, fontsize=8, loc="upper left")
        axes[-1].set_xticks(sorted(summary.year.unique()))
        fig.suptitle("Coverage of the historical Wednesday afternoon sample" +
                     (" (collection in progress)" if coverage["status"] == "preliminary" else ""))
        fig.savefig(temp / "historical_coverage.pdf")
        plt.close(fig)
        (temp / "summary_source.json").write_text(json.dumps({key: coverage[key] for key in
            ("status", "config_sha256", "deribit_coverage_sha256", "counts")}, indent=2) + "\n")
        for file in sorted(temp.iterdir()):
            file.replace(out / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/historical"))
    parser.add_argument("--config", type=Path, default=HISTORICAL_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    describe(args.cache, args.config, args.out)
