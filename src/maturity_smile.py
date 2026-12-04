"""Export the rule-selected BTC smile for the presentation from aggregate strike points."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import yaml

from .moments import DESIGN, ROOT, read_strips, sha


SMILE_DESIGN = ROOT / "docs/preregistration/wp5_u1_smile.yaml"


def select_expiry(cells, date):
    selection = cells.loc[cells.date.eq(date) & cells.forward_source.eq("same_expiry_future")].copy()
    if selection.empty:
        raise ValueError(f"No eligible same-expiry futures smile on the declared date {date}")
    return (selection.assign(strike_count=selection.call_strikes + selection.put_strikes)
            .sort_values(["strike_count", "both_wings_atm_sd", "expiry"], ascending=[False, False, True]).iloc[0])


def strike_points(options):
    points = (options.assign(cash_premium=options.price * options.index_price,
                             forward=options.basis * options.index_price)
              .groupby(["strike", "option_type"], as_index=False, observed=True)
              .agg(n_trades=("iv", "size"), iv_decimal=("iv", "median"), log_strike_over_forward=("log_m", "median"),
                   premium_btc=("price", "median"), premium_usd=("cash_premium", "median"),
                   forward_usd=("forward", "median"), t_days=("maturity_days", "median")))
    return points.sort_values("log_strike_over_forward").reset_index(drop=True)


def plot(points, summary, interpolator, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axis = plt.subplots(figsize=(8., 4.1), layout="constrained")
    x = points.log_strike_over_forward.to_numpy()
    grid = np.linspace(x.min(), x.max(), 401)
    axis.plot(grid, interpolator(grid), color="#151E2A", linewidth=1.6, alpha=.9, label="Smoothed IV")
    for option_type, name, color in (("P", "OTM puts", "#096AA5"), ("C", "OTM calls", "#BC5634")):
        rows = points.loc[points.option_type.eq(option_type)]
        axis.scatter(rows.log_strike_over_forward, rows.iv_decimal, s=22, color=color, zorder=3, label=name)
    axis.axhline(summary["atm_iv_decimal"], color="#6A737D", linestyle="--", linewidth=1.1, label="Flat ATM IV")
    axis.axvline(0, color="#A8B1B8", linewidth=.8, zorder=-1)
    axis.set(xlabel="Log strike / forward", ylabel="Annualised Black IV")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.5)
    fig.suptitle(f"BTC option trades on {summary['trade_date_utc']}", x=.09, ha="left", fontsize=14)
    expiry = pd.Timestamp(summary["expiry_utc"]).strftime("%d %b %Y %H:%M UTC")
    axis.set_title(f"{expiry} expiry  ·  T = {summary['median_maturity_days']:.4f} days  ·  "
                   f"{summary['n_trades']:,} trades, {summary['n_strike_side_points']} points", loc="left", fontsize=9.5)
    fig.savefig(output / "smile_example.pdf")
    fig.savefig(output / "smile_example.png", dpi=190)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--u1-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    date = pd.Timestamp(yaml.safe_load(SMILE_DESIGN.read_bytes())["date_utc"], tz="UTC")
    stamp = args.u1_dir / "u1_manifest.json"
    manifest = json.loads(stamp.read_bytes())
    sources = {args.cache / name: manifest["inputs"][name] for name in ("deribit_trades.parquet", "fred.parquet")}
    moments = args.u1_dir / "expiry_moments.csv"
    sources.update({args.config: manifest["inputs"][args.config.name],
                    DESIGN: manifest["inputs"][DESIGN.name], moments: manifest["outputs"][moments.name]})
    if any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError("Smile inputs must match the verified historical U1 observation grid")
    cells = pd.read_csv(moments, parse_dates=["date", "expiry"])
    chosen = select_expiry(cells, date)
    config = yaml.safe_load(args.config.read_bytes())
    options, _ = read_strips(args.cache, config["sample"], yaml.safe_load(DESIGN.read_bytes()))
    selected = options.loc[options.date.eq(date) & options.expiry.eq(chosen.expiry)]
    points = strike_points(selected)
    chain = f"BTC-{chosen.expiry.day}{chosen.expiry.strftime('%b%y').upper()}"
    points.insert(0, "contract", [f"{chain}-{strike:g}-{side}" for strike, side in zip(points.strike, points.option_type)])
    knots = points.groupby("log_strike_over_forward").iv_decimal.median().sort_index()
    curve = PchipInterpolator(knots.index, knots, extrapolate=False)
    summary = {"symbol_chain": chain, "trade_date_utc": str(date.date()), "expiry_utc": chosen.expiry.isoformat(),
               "window_utc": "–".join(config["sample"]["primary_window"]),
               "median_maturity_days": float(selected.maturity_days.median()),
               "n_trades": len(selected), "n_strike_side_points": len(points),
               "n_distinct_strikes": int(points.strike.nunique()), "atm_iv_decimal": float(curve(0)),
               "forward_source": chosen.forward_source, "min_strike_usd": float(points.strike.min()),
               "max_strike_usd": float(points.strike.max()), "median_forward_usd": float((selected.basis * selected.index_price).median()),
               "min_median_premium_btc": float(points.premium_btc.min()), "max_median_premium_btc": float(points.premium_btc.max()),
               "min_median_premium_usd": float(points.premium_usd.min()), "max_median_premium_usd": float(points.premium_usd.max()),
               "market_strip_excess_kurtosis": float(chosen.market_excess_kurtosis),
               "convex_strip_excess_kurtosis": float(chosen.convex_excess_kurtosis),
               "price_space_convex_monotone": bool(chosen.call_strip_convex_monotone)}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    points.to_csv(out / "smile_example.csv", index=False)
    pd.DataFrame([summary]).to_csv(out / "smile_example_summary.csv", index=False)
    plot(points, summary, curve, out)
    files = ("smile_example.pdf", "smile_example.png", "smile_example.csv", "smile_example_summary.csv")
    details = {"run_id": out.name, "u1_run_id": manifest["run_id"], "summary": summary,
               "inputs": {path.name: digest for path, digest in sources.items()}, "u1_manifest_sha256": sha(stamp),
               "rule_sha256": sha(SMILE_DESIGN), "code_sha256": sha(Path(__file__)),
               "outputs": {name: sha(out / name) for name in files}}
    (out / "smile_manifest.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
