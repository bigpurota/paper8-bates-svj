"""Reproduce Bates Table 1 and time a two-maturity pricing batch."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import yaml

from .pricing import BatesParams, price


TABLE1_TOLERANCE_CENTS = 0.0005


def table1_checks():
    """Return the prices and residuals used for R1 in the paper comparison."""
    with Path(__file__).with_name("paper_numbers.yaml").open(encoding="utf-8") as source:
        paper = yaml.safe_load(source)["table1"]
    strikes = np.array(paper["strikes"], dtype=float)
    spot, maturity, rate, carry, beta = 40, 0.25, 0.08, 0.02, 4
    forward = spot * np.exp(carry * maturity)
    rows = []
    for number, row in enumerate(paper["rows"], 1):
        parameters = row["params"].copy()
        v0 = parameters.pop("V0")
        alpha = parameters.pop("alpha_over_beta") * beta
        params = BatesParams(alpha=alpha, beta=beta, **parameters)
        estimates = price(forward, strikes, maturity, rate, v0, params, is_call=False)
        for strike, reference, estimate in zip(strikes, row["p_fourier"], estimates, strict=True):
            difference = float(estimate - reference)
            rows.append({
                "table_row": number, "strike_cents": float(strike),
                "paper_p_fourier_cents": reference, "our_p_fourier_cents": float(estimate),
                "diff_cents": difference, "abs_diff_cents": abs(difference),
                "within_tolerance": abs(difference) <= TABLE1_TOLERANCE_CENTS,
            })
    return rows


def pricing_benchmark(repeats=21):
    """Time 1,000 strikes at each of two maturities after one warm-up."""
    forward = 100.0
    strikes = np.linspace(80, 120, 1000)[None, :]
    maturities = np.array([[0.25], [0.5]])
    params = BatesParams(alpha=0.07, beta=1.5, sigma_v=0.45, rho=-0.45, lam=0.8, kbar=-0.04, delta=0.15)
    price(forward, strikes, maturities, 0.04, 0.05, params)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        price(forward, strikes, maturities, 0.04, 0.05, params)
        samples.append(1000 * (perf_counter() - start))
    return {
        "strikes_per_maturity": strikes.size,
        "maturities": len(maturities),
        "repeats": repeats,
        "median_ms": median(samples),
        "min_ms": min(samples),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/pricing"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = table1_checks()
    write_csv(args.out_dir / "table1_fourier.csv", rows)
    passed = sum(row["within_tolerance"] for row in rows)
    maximum = max(row["abs_diff_cents"] for row in rows)
    print(f"Table 1: {passed}/{len(rows)} pass, max |diff| = {maximum:.9f} cents")
    if len(rows) != 25 or passed != 25:
        raise SystemExit(1)

    benchmark = pricing_benchmark()
    write_csv(args.out_dir / "benchmark.csv", [benchmark])
    print(f"1,000 strikes x 2 maturities: {benchmark['median_ms']:.3f} ms median")


if __name__ == "__main__":
    main()
