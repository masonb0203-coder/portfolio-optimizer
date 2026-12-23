# Portfolio Optimizer

Estimating a portfolio is easy; the hard part is that the inputs are noise. This project solves the Markowitz mean-variance problem — the allocation with the most expected return for a given variance — and treats **estimation error**, not optimization, as the real problem: cleaned covariance matrices, an equilibrium prior for expected returns, and a walk-forward back-test against an equal-weight baseline that every result must survive.

![Walk-forward growth of $1: optimizer vs equal weight](assets/growth_of_1.png)

*Real-data walk-forward back-test (see Results; the universe, price data and run script for this chart are not in the repository): growth of $1, optimizer vs an equal-weight baseline on the same universe, schedule, and costs. The entire plotted span is out-of-sample.*

## Method

1. **Returns → estimates.** Daily adjusted closes → log returns → annualized mean vector μ and covariance matrix Σ over a rolling estimation window.
2. **Covariance cleaning.** Either Ledoit-Wolf constant-correlation shrinkage (a direct `covCor.m` port) or Marchenko-Pastur eigenvalue clipping — noisy eigenvalues are the main way sample covariances mislead an optimizer.
3. **Expected returns.** A Black-Litterman equilibrium prior Π = δΣw (reverse optimization from a prior portfolio) instead of raw sample means; in back-tests the prior anchors on inverse-variance weights, because historical market caps are not observable without look-ahead.
4. **Optimization.** Max-Sharpe and minimum-variance portfolios and the full efficient frontier, solved with SciPy SLSQP under full-investment, long-only, and per-position-cap constraints. An equal-risk-contribution (ERC) weighting is included as an estimation-light alternative.
5. **Walk-forward back-test.** At each rebalance the optimizer sees only the trailing window; the scored curve starts after the first training window, so no scored period is ever part of its own estimation sample. The equal-weight baseline rebalances on the same schedule with the same transaction costs. In the single-window optimization (`run_optimization`, used by the app) a provenance hash enforces that one cleaned Σ object serves Phases 2 and 3 (Phase 1 shows the raw sample Σ as a contrast); the back-test re-estimates Σ at each rebalance.

## Results (real data, walk-forward; not reproducible from this repository)

Computed on a fixed universe of **45 US-listed ETFs** spanning US equity styles, sectors, international equity, bonds and credit, real assets, and alternatives; daily adjusted closes from a commercial end-of-day feed; 3-year rolling estimation window; quarterly rebalancing; long-only with a 30% position cap; **net of 5 bp per side** transaction costs on both series; risk-free rate 4.3% (`config.yaml` defaults to 4.0%). Out-of-sample span: Aug 2021 → Aug 2026 (1,258 trading days, 20 rebalances). The equal-weight baseline uses the same universe, schedule, admission rules, and costs. The ticker list, the price data and the script that produced this table are not committed; `tools/run_backtest.py` (below) regenerates a table of this shape, with a provenance file, from any provider.

| | Optimizer (Ledoit-Wolf) | Optimizer (MP clipping) | Equal weight |
|---|---|---|---|
| Annualized Sharpe | 0.75 | 0.71 | 0.47 |
| CAGR | 20.2% | 19.7% | 9.3% |
| Max drawdown | −24.4% | −24.4% | −16.6% |
| Information ratio vs 1/N | 0.81 | 0.75 | — |

The chart above is the Ledoit-Wolf run. **Read the fine print before quoting these.** The bootstrap 95% interval on the Sharpe difference includes zero for both estimators (LW: [−0.25, +0.81]; MP: [−0.31, +0.79]) — five years of daily data cannot statistically separate the optimizer from equal weight. The optimizer's drawdown is *worse* than the baseline's; its advantage is return-side. These are back-test results, not a live track record.

## Run the demo (no API key, no network)

```bash
pip install -r requirements.txt
python run_demo.py
```

The demo generates **synthetic** price paths from a stated block-correlation covariance with a fixed seed (`data_providers.SyntheticProvider`), runs a walk-forward comparison of the Phase 3 optimizer leg (BL prior, Marchenko-Pastur Σ, position cap) against equal weight, and prints the same metrics — deterministic end to end. Its output describes generated paths, not real markets.

The Streamlit front end runs on the same synthetic default:

```bash
streamlit run app.py
```

## Run with your own data

Everything is configured in `config.yaml` (universe, windows, cap, costs, estimator, provider). Providers:

- **`csv`** — one wide CSV: first column a date, one column per ticker, values = split- and dividend-adjusted closes. Point `csv_path` at it.
- **`yfinance`** — Yahoo Finance daily auto-adjusted closes; no key required. Unofficial and subject to Yahoo's terms and rate limits, so snapshot the panel (below) rather than re-downloading.
- **`eodhd`** — EODHD end-of-day API with your own subscription. Set the `EODHD_API_TOKEN` environment variable (see `.env.example`); the token is read from the environment only, and no vendor data ships with or is committed to this repository.

Metrics for any back-test export can be recomputed standalone:

```bash
python run_demo.py   # writes results/demo_returns.csv
python tools/engine_metrics.py --returns results/demo_returns.csv --periods-per-year 252 --rf 0.04
```

## Reproduce a results table

`tools/run_backtest.py` runs the walk-forward comparison from `config.yaml` on any provider, once per covariance estimator, and writes `returns_<estimator>.csv`, `growth_<estimator>.png` and `provenance.json` (tickers kept, missing and dropped, panel span and hash, rebalance count, run parameters, config and price-file sha256, package versions):

```bash
# 1. Download once and keep a snapshot (data/ is gitignored; do not commit vendor data)
python tools/run_backtest.py --provider yfinance --tickers-file universe.txt \
    --end 2026-08-26 --estimators lw_cc mp_clip \
    --snapshot data/prices_yf.csv --out results/yf_run
# 2. Re-run offline from the snapshot: same numbers, no network
python tools/run_backtest.py --provider csv --csv-path data/prices_yf.csv \
    --tickers-file universe.txt --end 2026-08-26 --estimators lw_cc mp_clip \
    --out results/yf_rerun
```

## Limitations

- **Estimation error dominates.** Sample means are extremely noisy at these horizons; shrinkage and priors reduce but do not remove this. The statistical tie with equal weight above is the honest headline, not a footnote.
- **Survivorship.** The results universe is a current list of funds; funds that closed before today are absent, and late-inception funds enter once they have a year of history.
- **Cost model.** Proportional costs per unit turnover only — no spreads, market impact, or taxes.
- **Development overlap.** Parameters are long-standing defaults, but the system was developed on history overlapping the back-test window; this is a walk-forward back-test, not a pre-registered live experiment.

## Roadmap

- Black-Litterman investor views (P, Q, Ω with confidence mapping) on top of the equilibrium prior.
- Additional covariance estimators and a constraints sweep (how position caps move the frontier and the out-of-sample result).
- Turnover-aware rebalancing bands.

## References

- Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
- Ledoit, O., & Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *The Journal of Portfolio Management*, 30(4), 110–119.
- Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.

## License

MIT — see [LICENSE](LICENSE).
