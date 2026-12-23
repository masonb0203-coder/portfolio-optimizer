"""app.py — Streamlit front end for the portfolio optimizer.

Every default comes from config.yaml. With the default synthetic provider
the app runs with no API key and no network. Launch:

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import optimizer
import ragged
from data_providers import clean_prices, make_provider, split_cash

st.set_page_config(page_title="Portfolio Optimizer", layout="wide")


@st.cache_data(show_spinner="Loading prices…")
def load_prices(provider_name: str, tickers: tuple[str, ...], lookback_years: int,
                seed: int, csv_path: str) -> pd.DataFrame:
    provider = make_provider(provider_name, csv_path=csv_path, seed=seed)
    panel = provider.get_prices(list(tickers), "2015-01-02", "2030-12-31")
    return clean_prices(panel).tail(lookback_years * 252)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bt = cfg["backtest"]

    st.title("Portfolio Optimizer")
    st.caption("Markowitz mean-variance optimization with covariance cleaning, "
               "a Black-Litterman equilibrium prior, and a walk-forward "
               "back-test against an equal-weight baseline.")

    with st.sidebar:
        st.header("Settings")
        provider_name = st.selectbox(
            "Data provider", ("synthetic", "csv", "yfinance", "eodhd"),
            index=("synthetic", "csv", "yfinance", "eodhd").index(cfg["provider"]))
        if provider_name == "synthetic":
            st.info("Synthetic data: deterministic generated paths, "
                    "not real markets.")
        tickers_text = st.text_area("Tickers (one per line)",
                                    "\n".join(cfg["tickers"]), height=180)
        entered = [t.strip() for t in tickers_text.splitlines() if t.strip()]
        risky, cash = split_cash(entered, cfg.get("cash_tickers"))
        tickers = tuple(risky)
        if cash:
            st.info("Left out as cash (the risk-free rate stands for it): "
                    + ", ".join(cash))
        lookback = st.slider("Lookback (years)", 2, 12, int(cfg["lookback_years"]))
        rf = st.number_input("Risk-free rate (annual)", 0.0, 0.15,
                             float(cfg["rf"]), 0.005, format="%.3f")
        cap = st.slider("Position cap", 0.05, 1.0, float(cfg["max_weight"]), 0.05)
        estimator = st.selectbox("Covariance estimator", ("lw_cc", "mp_clip"),
                                 index=("lw_cc", "mp_clip").index(cfg["cov_estimator"]))
        st.subheader("Back-test")
        train_days = st.select_slider("Training window (days)",
                                      (252, 504, 756, 1008), int(bt["train_days"]))
        rebal_days = st.select_slider("Rebalance every (days)",
                                      (21, 63, 126, 252), int(bt["rebal_days"]))
        tc = st.number_input("Transaction cost (× one-way turnover)", 0.0, 0.01,
                             float(bt["transaction_cost"]), 0.0005, format="%.4f")

    if len(tickers) < 2:
        st.warning("Enter at least two tickers that are not cash funds.")
        return

    try:
        prices = load_prices(provider_name, tickers, lookback,
                             int(cfg.get("seed", 7)), cfg.get("csv_path", ""))
    except Exception as exc:  # noqa: BLE001 — surface provider errors in the UI
        st.error(f"Could not load prices: {exc}")
        return

    rect = prices.dropna()
    result = optimizer.run_optimization(
        rect, rf=rf, max_weight=cap, cov_estimator=estimator,
        # Synthetic column names are not real symbols: skip the market-cap
        # lookup. Other providers try it; a failed lookup falls back to an
        # equal-weight prior with a warning (optimizer.bl_equilibrium).
        market_caps=provider_name != "synthetic")
    tab_frontier, tab_weights, tab_backtest = st.tabs(
        ["Efficient frontier", "Weights", "Walk-forward back-test"])

    with tab_frontier:
        p1, p3 = result["phase1"], result["phase3"]
        chart = pd.DataFrame({
            "vol_raw": pd.Series(p1["frontier_vols"]),
            "ret_raw": pd.Series(p1["frontier_rets"]),
            "vol_bl": pd.Series(p3["frontier_vols"]),
            "ret_bl": pd.Series(p3["frontier_rets"]),
        })
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(chart["vol_raw"] * 100, chart["ret_raw"] * 100, lw=1.5,
                label="Raw sample μ/Σ (uncapped)")
        ax.plot(chart["vol_bl"] * 100, chart["ret_bl"] * 100, lw=1.8,
                label=f"BL equilibrium rf + Π on cleaned Σ (cap {cap:.0%})")
        m = p3["msr_metrics"]
        ax.scatter([m["volatility"] * 100], [m["return"] * 100], s=60, zorder=5,
                   label=f"Max-Sharpe portfolio (Sharpe {m['sharpe']:.2f})")
        ax.set_xlabel("Volatility, % (annualized)")
        ax.set_ylabel("Expected return, % (annualized)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        st.pyplot(fig)
        st.caption(f"Estimator: {result['pca_info'].get('estimator', 'mp_clip')} · "
                   f"Σ provenance: {result['sigma_id'][:12]}… · "
                   f"{rect.shape[0]} rows × {rect.shape[1]} assets")

    with tab_weights:
        w_msr = pd.Series(result["phase3"]["w_msr"], index=result["tickers"],
                          name="Max Sharpe (BL Π)")
        w_erc = pd.Series(ragged.erc_weights(result["cov_clean"], cap),
                          index=result["tickers"], name="Equal Risk Contribution")
        st.bar_chart(pd.concat([w_msr, w_erc], axis=1))
        st.dataframe(pd.concat([w_msr, w_erc], axis=1)
                     .style.format("{:.2%}"), use_container_width=True)

    with tab_backtest:
        opt_label, ew_label = "Phase 3 — BL Π, cap", "Equal Weight"
        curves, _ = ragged.run_backtest_ragged(
            prices, train_days=train_days, rebal_days=rebal_days,
            transaction_cost=tc, max_weight=cap, rf=rf,
            min_train_obs=int(bt["min_train_obs"]),
            include=(opt_label, ragged.ERC_LABEL, ew_label),
            cov_estimator=estimator)
        st.line_chart(pd.DataFrame({k: v for k, v in curves.items()}))
        rows = {k: optimizer.compute_metrics(v, rf) for k, v in curves.items()}
        table = pd.DataFrame(rows).T
        st.dataframe(table.style.format("{:.3f}"), use_container_width=True)
        st.caption("Every scored period is out-of-sample: each rebalance "
                   "trains only on the window before it. Costs are charged "
                   "to every leg identically.")


main()
