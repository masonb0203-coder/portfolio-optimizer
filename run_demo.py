"""run_demo.py — end-to-end walk-forward demo on SYNTHETIC data. No API key,
no network, deterministic.

Generates a synthetic price panel (see ``data_providers.SyntheticProvider``
for the stated covariance structure and seed), runs the walk-forward
back-test — the mean-variance optimizer leg vs an equal-weight baseline on
the same schedule and costs — then prints the annualized metrics and saves:

    results/demo_returns.csv   per-period simple returns (all out-of-sample)
    results/demo_growth.png    growth of $1, optimizer vs equal weight

Every number this script prints is computed from synthetic data and says
nothing about real markets. Usage:  python run_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import engine_metrics  # noqa: E402
import ragged  # noqa: E402
from data_providers import SyntheticProvider, clean_prices, split_cash  # noqa: E402


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bt = cfg["backtest"]
    tickers, _ = split_cash(list(cfg["tickers"]), cfg.get("cash_tickers"))

    print("=== SYNTHETIC DATA DEMO: output describes generated paths, "
          "not real markets ===")
    provider = SyntheticProvider(seed=int(cfg.get("seed", 7)))
    panel = provider.get_prices(tickers, "2015-01-02", "2030-12-31")
    panel = clean_prices(panel).tail(int(cfg["lookback_years"]) * 252)
    print(f"panel: {panel.shape[0]} rows x {panel.shape[1]} assets, "
          f"{panel.index[0].date()} -> {panel.index[-1].date()}")

    opt_label, ew_label = "Phase 3 — BL Π, cap", "Equal Weight"
    curves, _ = ragged.run_backtest_ragged(
        panel,
        train_days=int(bt["train_days"]),
        rebal_days=int(bt["rebal_days"]),
        transaction_cost=float(bt["transaction_cost"]),
        max_weight=float(cfg["max_weight"]),
        rf=float(cfg["rf"]),
        min_train_obs=int(bt["min_train_obs"]),
        include=(opt_label, ew_label),
    )
    pv_opt, pv_ew = curves[opt_label], curves[ew_label]
    r_opt, r_ew = pv_opt.pct_change().dropna(), pv_ew.pct_change().dropna()

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    returns_path = out / "demo_returns.csv"
    pd.DataFrame({"period": r_opt.index.strftime("%Y-%m-%d"),
                  "optimizer": r_opt.values,
                  "equal_weight": r_ew.values,
                  "oos": 1}).to_csv(returns_path, index=False)
    print(f"wrote {returns_path}\n")

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.plot(pv_opt.index, pv_opt.values, lw=1.8, label="Optimizer (walk-forward)")
    ax.plot(pv_ew.index, pv_ew.values, lw=1.8, label="Equal weight")
    ax.set_ylabel("Growth of $1")
    ax.set_title("SYNTHETIC demo — optimizer vs equal weight (walk-forward)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "demo_growth.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {out / 'demo_growth.png'}\n")

    return engine_metrics.main(["--returns", str(returns_path),
                                "--periods-per-year", "252",
                                "--rf", str(cfg["rf"])])


if __name__ == "__main__":
    raise SystemExit(main())
