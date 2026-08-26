"""engine_metrics.py — annualized metrics + the finished sentence from a returns CSV.

Standalone: numpy + pandas only, no repo imports.

Input CSV columns:
    period        ISO date (or any per-period label)
    optimizer     simple return of the optimizer, decimal
    equal_weight  simple return of the equal-weight baseline, decimal
    oos           1 = out-of-sample (walk-forward) period, 0 = in-sample

All reported statistics are computed on the oos == 1 rows only.

Usage:
    python tools/engine_metrics.py --returns results/returns.csv \
        --periods-per-year 252 [--rf 0.043] [--n-boot 10000] [--seed 0]

Prints: annualized Sharpe for both series, the percent difference, a circular
block-bootstrap 95% interval on the Sharpe difference, CAGR, max drawdown,
information ratio, and the finished sentence. If the interval includes zero,
the sentence opens "In a back-test" instead of "Out of sample" — no claim of
an established edge.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd


def annualized_sharpe(r: np.ndarray, periods_per_year: int, rf_annual: float) -> float:
    """Arithmetic per-period excess returns, sample std (ddof=1), × sqrt(P)."""
    excess = r - rf_annual / periods_per_year
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")


def cagr(r: np.ndarray, periods_per_year: int) -> float:
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return float("nan")
    return growth ** (periods_per_year / len(r)) - 1.0


def max_drawdown(r: np.ndarray) -> float:
    """Most negative peak-to-trough decline of the cumulative curve (negative decimal)."""
    curve = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(curve)
    return float((curve / peak - 1.0).min())


def information_ratio(opt: np.ndarray, ew: np.ndarray, periods_per_year: int) -> float:
    active = opt - ew
    sd = active.std(ddof=1)
    return float(active.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")


def block_bootstrap_sharpe_diff(
    opt: np.ndarray,
    ew: np.ndarray,
    periods_per_year: int,
    rf_annual: float,
    n_boot: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile 95% CI on (Sharpe_opt − Sharpe_ew).

    Circular block bootstrap on PAIRED rows (both series resampled with the
    same time indices, preserving their cross-correlation), block length
    ceil(N^(1/3)).
    """
    n = len(opt)
    block = max(1, math.ceil(n ** (1.0 / 3.0)))
    n_blocks = math.ceil(n / block)
    rng = np.random.default_rng(seed)

    starts = rng.integers(0, n, size=(n_boot, n_blocks))                # (B, K)
    offsets = np.arange(block)                                          # (block,)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n             # (B, K, block)
    idx = idx.reshape(n_boot, -1)[:, :n]                                # (B, N)

    rf_p = rf_annual / periods_per_year
    root_p = math.sqrt(periods_per_year)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        o = opt[idx[b]] - rf_p
        e = ew[idx[b]] - rf_p
        so, se = o.std(ddof=1), e.std(ddof=1)
        s_o = o.mean() / so * root_p if so > 0 else np.nan
        s_e = e.mean() / se * root_p if se > 0 else np.nan
        diffs[b] = s_o - s_e
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--returns", required=True, help="CSV: period, optimizer, equal_weight, oos")
    ap.add_argument("--periods-per-year", type=int, required=True, choices=(12, 52, 252))
    ap.add_argument("--rf", type=float, default=0.0,
                    help="annual risk-free rate for Sharpe excess returns (default 0.0)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.returns)
    required = {"period", "optimizer", "equal_weight", "oos"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: {args.returns} is missing column(s): {sorted(missing)}", file=sys.stderr)
        return 2

    n_total = len(df)
    oos = df[df["oos"] == 1]
    if oos.empty:
        print("ERROR: no oos == 1 rows — nothing out-of-sample to report.", file=sys.stderr)
        return 2

    opt = oos["optimizer"].to_numpy(dtype=float)
    ew = oos["equal_weight"].to_numpy(dtype=float)
    n = len(opt)
    p = args.periods_per_year

    s_opt = annualized_sharpe(opt, p, args.rf)
    s_ew = annualized_sharpe(ew, p, args.rf)
    diff = s_opt - s_ew
    pct = (diff / abs(s_ew) * 100.0) if s_ew != 0 else float("nan")
    lo, hi = block_bootstrap_sharpe_diff(opt, ew, p, args.rf, args.n_boot, args.seed)
    includes_zero = lo <= 0.0 <= hi

    cagr_opt, cagr_ew = cagr(opt, p), cagr(ew, p)
    dd_opt, dd_ew = max_drawdown(opt), max_drawdown(ew)
    ir = information_ratio(opt, ew, p)

    years = n / p
    print(f"Input: {args.returns} - {n_total} rows total, {n} out-of-sample "
          f"({n_total - n} in-sample), {p} periods/year (~{years:.1f} years OOS)")
    print(f"Sharpe excess over rf = {args.rf:.3%} annual; block bootstrap: "
          f"B={args.n_boot}, circular, block={max(1, math.ceil(n ** (1/3)))}, "
          f"paired resampling, seed={args.seed}")
    print()
    print(f"{'':24}{'optimizer':>12}{'equal_weight':>14}")
    print(f"{'Annualized Sharpe':24}{s_opt:>12.4f}{s_ew:>14.4f}")
    print(f"{'CAGR':24}{cagr_opt:>12.2%}{cagr_ew:>14.2%}")
    print(f"{'Max drawdown':24}{dd_opt:>12.2%}{dd_ew:>14.2%}")
    print()
    print(f"Sharpe difference (optimizer - equal_weight): {diff:+.4f} ({pct:+.1f}%)")
    print(f"Bootstrap 95% interval on the difference:     [{lo:+.4f}, {hi:+.4f}]"
          f"  -> {'INCLUDES zero' if includes_zero else 'excludes zero'}")
    print(f"Information ratio (active = optimizer - equal_weight): {ir:.4f}")
    print()

    direction = "higher" if diff >= 0 else "lower"
    opener = "In a back-test," if includes_zero else "Out of sample,"
    sentence = (
        f"{opener} it earned a Sharpe ratio of {s_opt:.2f} vs {s_ew:.2f} for "
        f"equal-weight ({abs(pct):.0f}% {direction}) across {n} periods, with max "
        f"drawdown {dd_opt * 100:.0f}% vs {dd_ew * 100:.0f}%."
    )
    print("SENTENCE:")
    print(sentence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
