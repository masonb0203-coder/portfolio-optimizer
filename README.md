# Portfolio Optimizer

Estimating a portfolio is easy; the hard part is that the inputs are noise. This project solves the Markowitz mean-variance problem — the allocation with the most expected return for a given variance — and treats **estimation error**, not optimization, as the real problem: cleaned covariance matrices, an equilibrium prior for expected returns, and a walk-forward back-test against an equal-weight baseline that every result must survive.

![Walk-forward growth of $1: optimizer vs equal weight](assets/growth_of_1.png)

*Real-data walk-forward back-test (the current table under Results): growth of $1, optimizer vs an equal-weight baseline on the same universe, schedule, and costs. The entire plotted span is out-of-sample. This is `growth_lw_cc.png` from the command shown there.*

## Method

1. **Returns → estimates.** Daily adjusted closes → log returns → annualized mean vector μ and covariance matrix Σ over a rolling estimation window.
2. **Covariance cleaning.** Either Ledoit-Wolf constant-correlation shrinkage (a direct `covCor.m` port) or Marchenko-Pastur eigenvalue clipping — noisy eigenvalues are the main way sample covariances mislead an optimizer.
3. **Expected returns.** A Black-Litterman equilibrium prior Π = δΣw (reverse optimization from a prior portfolio) instead of raw sample means. Π is an excess return, so the optimizer works with rf + Π and subtracts the risk-free rate once. In back-tests the prior anchors on inverse-variance weights, because historical market caps are not observable without look-ahead. It covers risky funds only: cash-like funds (`cash_tickers` in `config.yaml`) are left out for the optimizer and for equal weight alike, because the risk-free rate already stands for cash and a T-bill fund's near-zero variance would take almost the whole prior.
4. **Optimization.** Max-Sharpe and minimum-variance portfolios and the full efficient frontier, solved with SciPy SLSQP under full-investment, long-only, and per-position-cap constraints. With an equilibrium prior and no investor views, the max-Sharpe portfolio *is* the prior portfolio, whatever covariance matrix is used, until a position cap binds. That is a known property of Black-Litterman, and it means the back-tested leg is in effect a capped inverse-variance portfolio until views are added (see Roadmap). An equal-risk-contribution (ERC) weighting is included as an estimation-light alternative.
5. **Walk-forward back-test.** At each rebalance the optimizer sees only the trailing window; the scored curve starts after the first training window, so no scored period is ever part of its own estimation sample. The equal-weight baseline rebalances on the same schedule with the same transaction costs. In the single-window optimization (`run_optimization`, used by the app) a provenance hash enforces that one cleaned Σ object serves Phases 2 and 3 (Phase 1 shows the raw sample Σ as a contrast); the back-test re-estimates Σ at each rebalance.

## Results (real data, walk-forward)

### Current table: free Yahoo Finance data

**The optimizer trails equal weight over this span.** Its Sharpe ratio is 0.11 against 0.48, and the bootstrap 95% interval on the difference excludes zero.

| | Optimizer (Ledoit-Wolf or MP clipping) | Equal weight |
|---|---|---|
| Annualized Sharpe | 0.11 | 0.48 |
| CAGR | 4.9% | 9.5% |
| Annualized volatility | 7.2% | 11.3% |
| Max drawdown | −15.7% | −16.9% |
| Information ratio vs 1/N | −0.91 | — |
| Sharpe difference vs 1/N, 95% interval | −0.37 [−0.64, −0.12] | — |

The two covariance estimators share a column because they give the same portfolio: the 30% cap never binds (the largest weight is 16.9%), so both return the inverse-variance prior. That portfolio is low-volatility and bond-heavy, with 42% on average in the seven rates and credit funds, over five years in which stocks did much better than bonds (VTI returned 12.4% a year, BND −0.2%). These are back-test results, not a live track record.

Setup: the **45 US-listed ETFs** in `universe.txt` less BIL, a T-bill fund treated as cash, which leaves 44: US equity styles (10), sectors (9), international equity (8), rates and credit (7), real assets and commodities (6), trend and alternatives (3), and preferreds (1). Prices are Yahoo Finance daily auto-adjusted closes (the field `YFinanceProvider` downloads), fetched 2026-12-15; panel 2018-08-17 → 2026-08-26 (2,016 rows). Rolling estimation window of up to 756 trading days (3 years), cut to the history of the youngest fund held: 305 to 746 days at the first 10 rebalances, 756 at the last 10. Rebalancing every 63 trading days; long-only with a 30% position cap; **net of transaction costs** on both series (5 bp of one-way turnover, which is half the sum of absolute weight changes; the first trade falls before the scored span); risk-free rate 4.3%. Out-of-sample span: 2021-08-20 → 2026-08-26 (1,259 daily returns, 20 rebalances). A fund enters once it has 252 days of history: KMLM joins in February 2022, the other 43 are in from the start. The equal-weight baseline uses the same universe, schedule, admission rules, and costs.

Regenerate from the same price file (it is vendor data and is not committed; its sha256 is `2e5c2a1af29bdca76b6d4569f97e6e25e02512a2543775521ed3be15f50a0260`, panel sha256 `929b155508d40fa04629d23bdc9a22aed77194e5d1510288bd8aed62c2320219`):

```bash
python tools/run_backtest.py --provider csv --csv-path data/prices_yahoo_2026-12-15.csv \
    --tickers-file universe.txt --end 2026-08-26 --estimators lw_cc mp_clip \
    --out results/yahoo_2026-08-26
```

A fresh `--provider yfinance` download gives slightly different numbers, because Yahoo re-adjusts past prices for later dividends and splits.

### Correction (Dec 2026): earlier versions reported 0.75

Earlier versions of this README reported an optimizer Sharpe of 0.75 (Ledoit-Wolf) and 0.71 (MP clipping). The optimizer in this repository then had two errors:

1. The risk-free rate was subtracted twice, once inside Π and again in the Sharpe objective.
2. BIL, a T-bill fund, took 98% to 99.6% of the inverse-variance prior, which pushed Π close to zero for every fund.

Together they made every fund look worse than cash. A max-Sharpe solve then rewards volatility, so the "optimizer" held close to the most volatile portfolio the cap allowed, mostly US technology, growth and consumer-discretionary funds (XLK, QQQ, VUG, XLY). Its higher return came from that concentration, not from optimization.

The old table is kept for the record and should not be quoted as a max-Sharpe result. It came from a script outside this repository, on EODHD prices for the same 45 ETFs fetched 2026-08-26 that no longer exist, so it can't be re-run. Running the uncorrected code on the Yahoo prices, with BIL still in the universe and a 4.3% risk-free rate (the old `config.yaml` default was 4.0%), gives nearly the same numbers (Sharpe 0.77 and 0.73, max drawdown −24.4%).

| *Superseded* | Optimizer (Ledoit-Wolf) | Optimizer (MP clipping) | Equal weight |
|---|---|---|---|
| Annualized Sharpe | 0.75 | 0.71 | 0.47 |
| CAGR | 20.2% | 19.7% | 9.3% |
| Max drawdown | −24.4% | −24.4% | −16.6% |
| Information ratio vs 1/N | 0.81 | 0.75 | — |

Aug 2021 → Aug 2026 (1,258 trading days, 20 rebalances), risk-free rate 4.3%. Bootstrap 95% interval on the Sharpe difference: LW [−0.25, +0.81]; MP [−0.31, +0.79], both including zero.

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
python tools/engine_metrics.py --returns results/demo_returns.csv --periods-per-year 252 --rf 0.043
```

## Reproduce a results table

`tools/run_backtest.py` runs the walk-forward comparison from `config.yaml` on any provider, once per covariance estimator, and writes `returns_<estimator>.csv`, `weights_<estimator>.csv`, `growth_<estimator>.png` and `provenance.json` (tickers kept, left out as cash, missing and dropped, panel span and hash, rebalance count, run parameters, config and price-file sha256, package versions):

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

- **The prior carries the result.** Sample means are extremely noisy at these horizons, so the back-tested leg does not use them. It relies on the inverse-variance prior instead, which would be the best portfolio if all risky funds were uncorrelated and had the same expected excess return. Neither holds for these funds. Equal weight beating the optimizer above is the headline, not a footnote.
- **Survivorship.** The results universe is a current list of funds; funds that closed before today are absent, and late-inception funds enter once they have a year of history.
- **Cost model.** Proportional costs per unit turnover only — no spreads, market impact, or taxes.
- **Flat risk-free rate.** Sharpe ratios use 4.3% for the whole span, while BIL itself returned about 3.6% a year. A high flat rate weighs most on low-volatility portfolios such as this one.
- **Development overlap.** Parameters are long-standing defaults, but the system was developed on history overlapping the back-test window; this is a walk-forward back-test, not a pre-registered live experiment.

## Roadmap

- Black-Litterman investor views (P, Q, Ω with confidence mapping) on top of the equilibrium prior. Until then the choice of covariance estimator only matters where a cap binds.
- Additional covariance estimators and a constraints sweep (how position caps move the frontier and the out-of-sample result).
- Turnover-aware rebalancing bands.

## References

- Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
- Ledoit, O., & Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *The Journal of Portfolio Management*, 30(4), 110–119.
- Black, F., & Litterman, R. (1992). Global Portfolio Optimization. *Financial Analysts Journal*, 48(5), 28–43.

## License

MIT — see [LICENSE](LICENSE).
