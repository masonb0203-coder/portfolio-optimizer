"""
optimizer.py — Core computation module for the Portfolio Optimizer
===================================================================
No Streamlit imports here — pure Python/NumPy/pandas/SciPy only.

Public API
----------
fetch_prices(tickers, lookback_years)           → pd.DataFrame
compute_stats(prices, trading_days)             → (log_returns, mu, cov)
pca_clean_cov(cov_mat, n, T)                   → (cov_clean, info)
bl_equilibrium(cov_clean, tickers, mu_vec, rf)  → (w_mkt, delta, pi)
bl_equilibrium_from_weights(cov_clean, w_mkt,
                            mu_vec, rf)         → (w_mkt, delta, pi)
inverse_variance_weights(cov_mat)               → np.ndarray
run_optimization(prices, rf, max_weight,
                 n_frontier, trading_days,
                 cov_estimator)                  → dict
run_backtest(prices, train_days, rebal_days,
             transaction_cost, max_weight, rf)  → (results, rebal_logs)
compute_metrics(pv_series, rf)                  → dict
"""

import hashlib
import sys
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

TRADING_DAYS = 252

# A ticker with no real print in this many rows before panel end is treated
# as delisted/halted and dropped (see fetch_prices).
STALE_TOLERANCE_ROWS = 10


# ── 1. Data ───────────────────────────────────────────────────────────────────

def fetch_prices(tickers: list[str], lookback_years: int,
                 dropna: bool = True,
                 dropped_out: list[str] | None = None) -> pd.DataFrame:
    """
    Download adjusted closing prices from Yahoo Finance.

    Returns a clean DataFrame: rows = trading days, cols = tickers.
    Forward-fills short gaps (up to 5 rows — holidays, odd missing prints;
    NOT unlimited, so a delisted ticker is not carried flat forever), drops
    tickers with no real print in the last ``STALE_TOLERANCE_ROWS`` rows
    (delisted/halted — a flat series would fake 0.0 returns and near-zero
    vol and dominate min-variance solutions), then:

    - ``dropna=True`` (default, original behavior): drops rows with any
      remaining NaN — the panel is truncated to the youngest asset's
      first print, so the result is rectangular.
    - ``dropna=False``: keeps ragged start dates. Only rows where EVERY
      ticker is NaN are dropped; a late-inception asset has leading NaNs
      until its first print. Downstream consumers must be NaN-aware
      (see ragged.py).

    ``dropped_out``, when provided, is extended with the tickers this
    function DELIBERATELY dropped as stale/delisted — a deterministic
    verdict given the data, unlike a symbol yfinance simply returned
    nothing for (which may be a transient outage).

    Raises
    ------
    ValueError  if no valid price data is returned.
    """
    from datetime import datetime, timedelta

    end   = datetime.today()
    start = end - timedelta(days=365 * lookback_years + 10)  # small buffer

    raw = yf.download(
        tickers    = tickers,
        start      = start.strftime("%Y-%m-%d"),
        end        = end.strftime("%Y-%m-%d"),
        auto_adjust= True,
        progress   = False,
    )

    # yfinance returns MultiIndex when multiple tickers are requested
    if isinstance(raw.columns, pd.MultiIndex):
        prices_raw = raw["Close"].copy()
    else:
        prices_raw = raw[["Close"]].copy()
        prices_raw.columns = tickers

    # Keep only requested tickers (in order)
    available = [t for t in tickers if t in prices_raw.columns]
    if not available:
        raise ValueError("No price data returned. Check ticker symbols.")
    prices_raw = prices_raw[available]

    prices = prices_raw.ffill(limit=5)

    # Drop delisted/stale tickers: no real print near the panel end means the
    # series is dead — filling it forward would fabricate a zero-vol asset.
    if len(prices) > STALE_TOLERANCE_ROWS:
        cutoff = prices.index[-STALE_TOLERANCE_ROWS]
        stale = [
            t for t in prices.columns
            if prices[t].last_valid_index() is None
            or prices[t].last_valid_index() < cutoff
        ]
        if stale:
            print(
                f"[optimizer] dropping stale/delisted ticker(s) — no price in "
                f"the last {STALE_TOLERANCE_ROWS} rows: {stale}",
                file=sys.stderr,
            )
            prices = prices.drop(columns=stale)
            if dropped_out is not None:
                dropped_out.extend(stale)
            if prices.shape[1] == 0:
                raise ValueError("All tickers are stale/delisted after cleaning.")

    prices = prices.dropna() if dropna else prices.dropna(how="all")

    if prices.empty:
        raise ValueError(
            "Price data is empty after cleaning. "
            "Try fewer tickers or a shorter lookback."
        )

    return prices


# ── 2. Statistics ─────────────────────────────────────────────────────────────

def compute_stats(
    prices: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Compute log returns, annualised μ vector, and annualised covariance matrix Σ.

    Returns
    -------
    log_returns : pd.DataFrame  shape (T-1, n)
    mu_vec      : np.ndarray    shape (n,)   annualised expected returns
    cov_mat     : np.ndarray    shape (n, n) annualised sample covariance
    """
    log_returns = np.log(prices / prices.shift(1)).dropna()
    mu_vec      = log_returns.mean().values * trading_days
    cov_mat     = log_returns.cov().values  * trading_days
    return log_returns, mu_vec, cov_mat


# ── 3. PCA Covariance Cleaning (Marchenko-Pastur) ────────────────────────────

def pca_clean_cov(
    cov_mat: np.ndarray,
    n: int,
    T: int,
) -> tuple[np.ndarray, dict]:
    """
    Apply Marchenko-Pastur spectral cleaning to a covariance matrix.

    Algorithm
    ---------
    1. Eigendecompose Σ = Q Λ Q^T  (eigh — symmetric, stable)
    2. Compute MP upper threshold  λ⁺ = σ²(1 + √(n/T))²
    3. Replace noise eigenvalues (λ ≤ λ⁺) with their mean
       — preserves tr(Σ) exactly
    4. Reconstruct Σ_clean = Q Λ_clean Q^T

    Returns
    -------
    cov_clean : np.ndarray  shape (n, n)  PSD, symmetric
    info      : dict  diagnostics — keys: eigenvalues, lambda_clean,
                lambda_plus, n_signal, n_noise, Q
    """
    eigenvalues_raw, Q_raw = np.linalg.eigh(cov_mat)

    # Sort descending
    idx         = np.argsort(eigenvalues_raw)[::-1]
    eigenvalues = eigenvalues_raw[idx]
    Q           = Q_raw[:, idx]

    # Marchenko-Pastur threshold
    q           = n / T
    sigma2      = np.trace(cov_mat) / n
    lambda_plus = sigma2 * (1 + np.sqrt(q)) ** 2

    noise_mask  = eigenvalues <= lambda_plus
    noise_mean  = eigenvalues[noise_mask].mean() if noise_mask.any() else eigenvalues[-1]

    lambda_clean              = eigenvalues.copy()
    lambda_clean[noise_mask]  = noise_mean

    cov_clean = Q @ np.diag(lambda_clean) @ Q.T
    cov_clean = (cov_clean + cov_clean.T) / 2  # symmetrise floating-point drift

    # Diagnostics dict (callers can ignore)
    info = {
        "eigenvalues"   : eigenvalues,
        "lambda_clean"  : lambda_clean,
        "lambda_plus"   : lambda_plus,
        "n_signal"      : int((~noise_mask).sum()),
        "n_noise"       : int(noise_mask.sum()),
        "Q"             : Q,
    }
    return cov_clean, info


# ── 3b. Single-Σ invariant ──────────────────────

def sigma_hash(cov: np.ndarray) -> str:
    """Provenance hash of a covariance matrix: sha256 over its shape and exact
    float64 bytes.

    A pure function of the MATRIX — no tickers, no estimator name — so any two
    modules can compute it independently and compare without coordinating on
    metadata. Provenance context travels alongside in
    ``run_optimization``'s ``sigma_provenance``.
    """
    a = np.ascontiguousarray(np.asarray(cov, dtype=np.float64))
    h = hashlib.sha256()
    h.update(b"sigma-v1|")
    h.update(repr(a.shape).encode("utf-8"))
    h.update(b"|")
    h.update(a.tobytes())
    return h.hexdigest()


def assert_sigma_unchanged(cov: np.ndarray, expected: str, where: str) -> None:
    """Enforce the single-Σ invariant at a hand-off point.

    One Σ object per run across equilibrium/optimizer/metrics (provenance
    hash). Every consumer inside ``run_optimization`` must see the
    same matrix, and none may mutate it in place.

    A plain ``raise``, not ``assert`` — ``python -O`` strips ``assert``, and an
    invariant that vanishes under optimisation is not an invariant.
    """
    got = sigma_hash(cov)
    if got != expected:
        raise AssertionError(
            f"Single-Σ invariant violated at {where}: Σ hashes to {got[:12]}… "
            f"but the run's Σ is {expected[:12]}…. Either a consumer mutated "
            "Σ in place or a second covariance was introduced mid-run."
        )


# ── 4. Black-Litterman Equilibrium Returns ───────────────────────────────────

def bl_equilibrium_from_weights(
    cov_clean: np.ndarray,
    w_mkt: np.ndarray,
    mu_vec: np.ndarray,
    rf: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Black-Litterman equilibrium returns from a GIVEN prior weight vector.

    The pure math of ``bl_equilibrium`` (risk-aversion clamp + Π), decoupled
    from the market-cap fetch so callers can supply any point-in-time prior:
    live caps for prospective use, or backtest-safe anchors like
    ``inverse_variance_weights`` (historical caps are not observable).

    Π is an EXCESS return: δ is built from the prior's return minus ``rf``, so
    ``w·Π`` is already net of the risk-free rate. ``_max_sharpe`` and the
    frontier work in total returns (they subtract ``rf`` themselves), so hand
    them ``rf + pi``. Passing bare ``pi`` subtracts ``rf`` twice; when that
    makes every asset look worse than cash, "max Sharpe" turns into
    "max volatility".

    With no investor views the uncapped max-Sharpe portfolio of
    ``rf + pi`` is ``w_mkt`` itself, for any positive-definite Σ: the
    optimizer returns its prior, and Σ matters only where a cap binds.

    Returns (w_mkt, delta, pi) — same shape as ``bl_equilibrium``.
    """
    w_mkt = np.asarray(w_mkt, dtype=float)

    mkt_ret = float(w_mkt @ mu_vec)
    mkt_var = float(w_mkt @ cov_clean @ w_mkt)
    delta   = float(np.clip((mkt_ret - rf) / mkt_var if mkt_var > 1e-8 else 2.5, 1.0, 5.0))

    pi = delta * cov_clean @ w_mkt
    return w_mkt, delta, pi


def inverse_variance_weights(cov_mat: np.ndarray) -> np.ndarray:
    """Prior anchor for backtests: w ∝ 1/σ², from the training window only.

    Point-in-time by construction — unlike market caps, which yfinance only
    exposes as of TODAY (using them at historical rebalances is look-ahead).
    Assets with non-finite or non-positive variance get zero weight; if none
    have a valid variance, falls back to equal weight.

    For RISKY assets only. A cash-like fund (T-bills) has almost no variance
    and would take nearly the whole prior, although its expected excess
    return is zero by definition; ``rf`` already represents cash. Leave such
    funds out of the panel (``cash_tickers`` in config.yaml).
    """
    var = np.diag(np.asarray(cov_mat, dtype=float)).astype(float).copy()
    bad = ~np.isfinite(var) | (var <= 0)
    if bad.all():
        return np.ones(len(var)) / len(var)
    inv = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, var))
    w = inv / inv.sum()
    if len(w) > 2 and w.max() > 0.9:
        warnings.warn(f"inverse_variance_weights: one asset takes {w.max():.0%} "
                      "of the prior. If it is a cash-like fund, list it under "
                      "cash_tickers in config.yaml.")
    return w


def bl_equilibrium(
    cov_clean: np.ndarray,
    tickers: list[str],
    mu_vec: np.ndarray,
    rf: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Compute Black-Litterman market-implied equilibrium returns.

    Steps
    -----
    1. Fetch market caps (marketCap for stocks, totalAssets for ETFs)
    2. Normalise to within-universe weights w_mkt
    3. Estimate risk aversion δ = (w_mkt^T μ - rf) / (w_mkt^T Σ w_mkt)
       clamped to [1.0, 5.0]
    4. Π = δ × Σ_clean × w_mkt

    Returns
    -------
    w_mkt : np.ndarray  market cap weights (sum to 1)
    delta : float       risk aversion coefficient
    pi    : np.ndarray  equilibrium EXCESS return vector (net of rf)
    """
    caps = []
    for t in tickers:
        try:
            info = yf.Ticker(t).info or {}
        except Exception as exc:  # noqa: BLE001 — offline, rate limit, bad symbol
            # A prior built from the caps that DID load would silently give
            # the failed name zero weight; use an equal-weight prior for all.
            warnings.warn(f"market-cap lookup failed for {t} "
                          f"({type(exc).__name__}); using an equal-weight "
                          "prior for every ticker.")
            return bl_equilibrium_from_weights(
                cov_clean, np.ones(len(tickers)) / len(tickers), mu_vec, rf)
        cap  = (
            info.get("marketCap")
            or info.get("totalAssets")
            or info.get("netAssets")
            or 0
        )
        caps.append(max(cap, 0))

    caps  = np.array(caps, dtype=float)
    total = caps.sum()
    if total == 0:
        w_mkt = np.ones(len(tickers)) / len(tickers)
    else:
        w_mkt = caps / total

    return bl_equilibrium_from_weights(cov_clean, w_mkt, mu_vec, rf)


# ── 5. Portfolio metric helpers ───────────────────────────────────────────────

def _port_return(w, mu):     return float(w @ mu)
def _port_vol(w, cov):       return float(np.sqrt(w @ cov @ w))
def _port_sharpe(w, mu, cov, rf): return (_port_return(w, mu) - rf) / _port_vol(w, cov)


def _check_cap_feasible(n, max_weight):
    """Sum-to-1 with a per-asset cap needs n·cap ≥ 1 — fail loudly, not by
    silently returning weights that violate the advertised cap."""
    if n * max_weight < 1.0 - 1e-9:
        raise ValueError(
            f"Position cap {max_weight:.1%} is infeasible for {n} assets "
            f"(max total weight {n * max_weight:.1%} < 100%). "
            "Raise the cap or add assets."
        )


def _max_sharpe(mu_vec, cov_mat, n, rf, max_weight=1.0):
    """Find the maximum Sharpe ratio portfolio via SLSQP.

    ``mu_vec`` holds TOTAL expected returns; ``rf`` is subtracted here, once.
    Warns when no feasible portfolio is expected to beat ``rf``: the ratio is
    then negative everywhere and its maximum is a high-volatility portfolio,
    not an efficient one."""
    _check_cap_feasible(n, max_weight)
    if _max_feasible_return(mu_vec, max_weight) <= rf:
        warnings.warn("_max_sharpe: no feasible portfolio has an expected "
                      "return above rf; the solution favours volatility and "
                      "is not a meaningful max-Sharpe portfolio.")
    bounds     = tuple((0.0, max_weight) for _ in range(n))
    constraint = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    w0         = np.ones(n) / n

    def neg_sharpe(w):
        r = float(w @ mu_vec)
        v = float(np.sqrt(w @ cov_mat @ w))
        return -(r - rf) / v if v > 1e-10 else 0.0

    res = minimize(
        neg_sharpe, w0, method="SLSQP",
        bounds=bounds, constraints=[constraint],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if res.success:
        return np.clip(res.x, 0, max_weight)
    # Equal weight respects the cap (feasibility checked above), but never
    # fail silently — a masked solver failure once hid cap violations.
    warnings.warn(f"SLSQP failed in _max_sharpe ({res.message}); "
                  "falling back to equal weight.")
    return w0


def _min_variance(cov_mat, n, max_weight=1.0):
    """Find the minimum variance portfolio via SLSQP."""
    _check_cap_feasible(n, max_weight)
    bounds     = tuple((0.0, max_weight) for _ in range(n))
    constraint = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    w0         = np.ones(n) / n

    res = minimize(
        lambda w: float(np.sqrt(w @ cov_mat @ w)),
        w0, method="SLSQP",
        bounds=bounds, constraints=[constraint],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if res.success:
        return np.clip(res.x, 0, max_weight)
    warnings.warn(f"SLSQP failed in _min_variance ({res.message}); "
                  "falling back to equal weight.")
    return w0


def _max_feasible_return(mu_vec, max_weight):
    """Return of the FEASIBLE max-return portfolio under a per-asset cap:
    cap weight on the highest-μ assets until the budget of 1.0 is spent.
    (The old bound, sum(μ·cap) over ALL assets, is a portfolio with total
    weight n·cap — infeasible, so most frontier target-return solves were
    silently dropped.)"""
    budget, ret = 1.0, 0.0
    for i in np.argsort(mu_vec)[::-1]:
        w = min(max_weight, budget)
        ret += w * float(mu_vec[i])
        budget -= w
        if budget <= 1e-12:
            break
    return ret


def _efficient_frontier(mu_vec, cov_mat, n, rf, max_weight=1.0, n_points=200):
    """
    Trace the efficient frontier by solving 200 target-return problems.
    Returns arrays of (vols, rets, sharpes, weights).
    """
    w_mvp    = _min_variance(cov_mat, n, max_weight)
    ret_min  = _port_return(w_mvp, mu_vec)
    ret_max  = mu_vec.max() if max_weight == 1.0 else _max_feasible_return(mu_vec, max_weight)
    ret_max  = max(ret_max, ret_min)   # never a descending target range

    bounds     = tuple((0.0, max_weight) for _ in range(n))
    constraint_sum = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    w0         = np.ones(n) / n

    vols, rets, sharpes, weights = [], [], [], []

    for r_target in np.linspace(ret_min, ret_max, n_points):
        constraint_ret = {
            "type": "eq",
            "fun" : lambda w, r=r_target: float(w @ mu_vec) - r,
        }
        res = minimize(
            lambda w: float(np.sqrt(w @ cov_mat @ w)),
            w0, method="SLSQP",
            bounds=bounds,
            constraints=[constraint_sum, constraint_ret],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if res.success:
            w = res.x
            vols.append(_port_vol(w, cov_mat))
            rets.append(_port_return(w, mu_vec))
            sharpes.append(_port_sharpe(w, mu_vec, cov_mat, rf))
            weights.append(w)

    return (
        np.array(vols),
        np.array(rets),
        np.array(sharpes),
        np.array(weights),
    )


# ── 6. Full optimisation run (all 3 phases) ───────────────────────────────────

def run_optimization(
    prices: pd.DataFrame,
    rf: float,
    max_weight: float = 1.0,
    n_frontier: int = 200,
    trading_days: int = TRADING_DAYS,
    *,
    cov_estimator: str = "lw_cc",
    market_caps: bool = True,
) -> dict:
    """
    Run all three optimisation phases on the supplied price data.

    Returns a results dict with keys:
        tickers, log_returns, mu_vec, cov_mat,
        cov_clean, pca_info,
        w_mkt, delta, pi,
        phase1, phase2, phase3
    Each phase sub-dict has keys:
        w_mvp, w_msr,
        mvp_metrics, msr_metrics,
        frontier_vols, frontier_rets, frontier_sharpes, frontier_weights

    ``cov_estimator`` selects the Σ that Phases 2 and 3 solve against —
    ``result["cov_clean"]``:

    - ``"lw_cc"`` (default): Ledoit-Wolf constant-correlation shrinkage
      (``cov_estimators.lw_constant_correlation``).
    - ``"mp_clip"``: Marchenko-Pastur eigenvalue clipping via
      ``pca_clean_cov``.

    Phase 1 always shows the raw sample Σ regardless of this setting — it is
    the teaching contrast, not a delivered portfolio.

    ``market_caps=True`` anchors the BL prior on market caps looked up
    through yfinance (network; any failed lookup falls back to an
    equal-weight prior with a warning). ``market_caps=False`` anchors it on
    equal weights and makes no network call — the choice for synthetic
    panels, whose column names are not real symbols.
    """
    tickers = list(prices.columns)
    n       = len(tickers)

    # ── Stats ────────────────────────────────────────────────────────────────
    log_returns, mu_vec, cov_mat = compute_stats(prices, trading_days)
    T = len(log_returns)

    # ── Σ estimator selection ──────────
    if cov_estimator == "mp_clip":
        cov_clean, pca_info = pca_clean_cov(cov_mat, n, T)
    elif cov_estimator == "lw_cc":
        import cov_estimators   # lazy import
        cov_clean, _lw_delta = cov_estimators.lw_constant_correlation(log_returns)
        cov_clean = cov_clean * trading_days
        # r̄ for display: correlation is scale-invariant, so the T-1/annualised
        # cov_mat gives the identical value to the estimator's internal one.
        _d = np.sqrt(np.diag(cov_mat))
        _corr = cov_mat / np.outer(_d, _d)
        _r_bar = float((_corr.sum() - n) / (n * (n - 1)))
        pca_info = {"estimator": "lw_cc", "shrinkage": _lw_delta,
                    "r_bar": _r_bar}
    else:
        raise ValueError(
            f"unknown cov_estimator {cov_estimator!r}; expected 'mp_clip' "
            "(incumbent) or 'lw_cc'."
        )

    # ── Single-Σ invariant ────────────────────────────────────────────
    # From here, cov_clean is THE Σ of this run. Every consumer below —
    # equilibrium, Ω, the optimiser solves, diagnostics — must see this exact
    # matrix, and none may mutate it. Phase 1 is deliberately OUTSIDE the
    # invariant: it shows the raw sample Σ as a teaching contrast, not a
    # delivered portfolio.
    sigma_id = sigma_hash(cov_clean)

    # ── BL equilibrium ────────────────────────────────────────────────────────
    if market_caps:
        w_mkt, delta, pi = bl_equilibrium(cov_clean, tickers, mu_vec, rf)
    else:
        w_mkt, delta, pi = bl_equilibrium_from_weights(
            cov_clean, np.ones(n) / n, mu_vec, rf)
    assert_sigma_unchanged(cov_clean, sigma_id, "bl_equilibrium")

    def _phase_results(mu, cov, cap):
        w_mvp = _min_variance(cov, n, cap)
        w_msr = _max_sharpe(mu, cov, n, rf, cap)
        fv, fr, fs, fw = _efficient_frontier(mu, cov, n, rf, cap, n_frontier)

        def metrics(w):
            r = _port_return(w, mu)
            v = _port_vol(w, cov)
            return {"return": r, "volatility": v, "sharpe": (r - rf) / v}

        return {
            "w_mvp"             : w_mvp,
            "w_msr"             : w_msr,
            "mvp_metrics"       : metrics(w_mvp),
            "msr_metrics"       : metrics(w_msr),
            "frontier_vols"     : fv,
            "frontier_rets"     : fr,
            "frontier_sharpes"  : fs,
            "frontier_weights"  : fw,
        }

    # Phase 1 — raw Σ, historical μ, no cap (OUTSIDE the single-Σ invariant)
    phase1 = _phase_results(mu_vec, cov_mat,   1.0)
    # Phase 2 — Σ_clean, historical μ, no cap
    phase2 = _phase_results(mu_vec, cov_clean, 1.0)
    # Phase 3 — Σ_clean, BL Π, position cap
    #           (Π is an excess return; the solvers take total returns)
    phase3 = _phase_results(rf + pi, cov_clean, max_weight)
    assert_sigma_unchanged(cov_clean, sigma_id, "phase2/phase3 optimiser solves")

    result = {
        "tickers"     : tickers,
        "log_returns" : log_returns,
        "mu_vec"      : mu_vec,
        "cov_mat"     : cov_mat,
        "cov_clean"   : cov_clean,
        "pca_info"    : pca_info,
        "cov_estimator": cov_estimator,
        "sigma_id"    : sigma_id,
        "sigma_provenance": {
            "estimator"   : cov_estimator,
            "sigma_id"    : sigma_id,
            "n_assets"    : n,
            "n_obs"       : T,
            "trading_days": trading_days,
            "tickers"     : tuple(tickers),
        },
        "w_mkt"       : w_mkt,
        "delta"       : delta,
        "pi"          : pi,
        "phase1"      : phase1,
        "phase2"      : phase2,
        "phase3"      : phase3,
    }

    return result


# ── 7. Backtest ───────────────────────────────────────────────────────────────

def _backtest_single(
    prices: pd.DataFrame,
    strategy: str,
    train_days: int,
    rebal_days: int,
    tc: float,
    max_weight: float,
    rf: float,
    trading_days: int = TRADING_DAYS,
    bench_col: int = 0,
) -> tuple[pd.Series, list[dict]]:
    """
    Rolling out-of-sample backtest for one strategy.

    strategy options: 'p1' | 'p2' | 'p3' | 'equal' | 'vti_bh'
    ``bench_col`` is the column index the 'vti_bh' leg buys and holds —
    resolved by the caller (``run_backtest``) so the label always matches
    the asset actually held.

    The 'p3' leg anchors its Black-Litterman prior on training-window
    inverse-variance weights — NOT market caps, which yfinance only exposes
    as of today (using them at historical rebalances would be look-ahead).
    """
    n         = prices.shape[1]
    tickers   = list(prices.columns)
    all_dates = prices.index
    N         = len(all_dates)

    rebal_indices = list(range(train_days, N - 1, rebal_days))
    if not rebal_indices:
        raise ValueError(
            f"Not enough history for a backtest: {N} rows with "
            f"train_days={train_days}, rebal_days={rebal_days}. "
            "Reduce the training window or extend the lookback."
        )
    pv              = 1.0
    current_weights = np.ones(n) / n
    pv_dict         = {}
    rebal_log       = []

    for k, rebal_idx in enumerate(rebal_indices):
        # Training window
        train_prices  = prices.iloc[rebal_idx - train_days : rebal_idx]
        train_log_ret = np.log(train_prices / train_prices.shift(1)).dropna()
        T_train       = len(train_log_ret)
        mu_train      = train_log_ret.mean().values * trading_days
        cov_train     = train_log_ret.cov().values  * trading_days

        # Compute new weights
        if strategy == "equal":
            new_w = np.ones(n) / n

        elif strategy == "vti_bh":
            new_w            = np.zeros(n)
            new_w[bench_col] = 1.0

        elif strategy == "p1":
            new_w = _max_sharpe(mu_train, cov_train, n, rf, 1.0)

        elif strategy == "p2":
            cov_c, _ = pca_clean_cov(cov_train, n, T_train)
            new_w    = _max_sharpe(mu_train, cov_c, n, rf, 1.0)

        elif strategy == "p3":
            cov_c, _       = pca_clean_cov(cov_train, n, T_train)
            w_prior        = inverse_variance_weights(cov_train)
            _, _, pi_train = bl_equilibrium_from_weights(cov_c, w_prior, mu_train, rf)
            new_w          = _max_sharpe(rf + pi_train, cov_c, n, rf, max_weight)

        else:
            new_w = np.ones(n) / n

        # Transaction cost on turnover
        turnover  = 0.5 * np.sum(np.abs(new_w - current_weights))
        pv       *= 1 - tc * turnover

        # Test window
        next_idx   = rebal_indices[k + 1] if k + 1 < len(rebal_indices) else N - 1
        test_slice = prices.iloc[rebal_idx : next_idx + 1]

        rebal_log.append({
            "date"    : all_dates[rebal_idx],
            "weights" : new_w.copy(),
            "turnover": turnover,
        })

        pv_dict[test_slice.index[0]] = pv
        w = new_w.copy()

        for j in range(1, len(test_slice)):
            date        = test_slice.index[j]
            simple_rets = (test_slice.iloc[j].values / test_slice.iloc[j - 1].values) - 1.0
            pv         *= 1.0 + float(w @ simple_rets)
            pv_dict[date] = pv
            w = w * (1.0 + simple_rets)
            s = w.sum()
            if s > 0:
                w /= s

        current_weights = w

    pv_series = pd.Series(pv_dict).sort_index()
    pv_series = pv_series / pv_series.iloc[0]
    return pv_series, rebal_log


def run_backtest(
    prices: pd.DataFrame,
    train_days: int,
    rebal_days: int,
    transaction_cost: float,
    max_weight: float,
    rf: float,
    trading_days: int = TRADING_DAYS,
) -> tuple[dict, dict]:
    """
    Run all five strategies through the backtest engine.

    Returns
    -------
    results    : dict  label → pd.Series (portfolio value, normalised to 1.0)
    rebal_logs : dict  label → list of rebalancing dicts

    The buy-and-hold leg holds VTI when present, otherwise the first column —
    and its label names the asset actually held (a leg labeled 'VTI' that
    silently held something else once corrupted every benchmark comparison).
    """
    tickers      = list(prices.columns)
    bench_ticker = "VTI" if "VTI" in tickers else tickers[0]
    bench_col    = tickers.index(bench_ticker)

    strategies = {
        "Phase 1 — Raw Σ, hist μ"      : ("p1",     1.0),
        "Phase 2 — Σ_clean, hist μ"    : ("p2",     1.0),
        "Phase 3 — BL Π, cap"          : ("p3",     max_weight),
        "Equal Weight"                  : ("equal",  1.0),
        f"{bench_ticker} Buy-and-Hold"  : ("vti_bh", 1.0),
    }

    results    = {}
    rebal_logs = {}

    for label, (code, cap) in strategies.items():
        pv, log = _backtest_single(
            prices           = prices,
            strategy         = code,
            train_days       = train_days,
            rebal_days       = rebal_days,
            tc               = transaction_cost,
            max_weight       = cap,
            rf               = rf,
            trading_days     = trading_days,
            bench_col        = bench_col,
        )
        results[label]    = pv
        rebal_logs[label] = log

    # Align to common date range and re-normalise
    common_start = max(pv.index[0] for pv in results.values())
    common_end   = min(pv.index[-1] for pv in results.values())
    results = {k: v[common_start:common_end] for k, v in results.items()}
    results = {k: v / v.iloc[0] for k, v in results.items()}

    return results, rebal_logs


# ── 8. Performance metrics ────────────────────────────────────────────────────

def compute_metrics(pv_series: pd.Series, rf: float,
                    trading_days: int = TRADING_DAYS) -> dict:
    """
    Compute key out-of-sample performance statistics.

    Returns dict with:
        total_return, cagr, volatility, sharpe, max_drawdown, calmar

    Sharpe uses arithmetic daily excess returns, annualised by √periods —
    the same convention as ``tools/engine_metrics.annualized_sharpe``.
    """
    rets     = pv_series.pct_change().dropna()
    n_years  = (len(pv_series) - 1) / trading_days      # return periods, not prices
    total    = float(pv_series.iloc[-1]) - 1.0
    cagr     = float(pv_series.iloc[-1]) ** (1.0 / n_years) - 1.0 if n_years > 0 else 0.0
    vol      = float(rets.std()) * np.sqrt(trading_days)

    excess   = rets - rf / trading_days
    sd       = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    sharpe   = (float(excess.mean()) / sd * np.sqrt(trading_days)
                if np.isfinite(sd) and sd > 1e-12 else 0.0)

    rolling_max  = pv_series.cummax()
    drawdown     = (pv_series - rolling_max) / rolling_max
    max_dd       = float(drawdown.min())
    calmar       = cagr / abs(max_dd) if max_dd != 0 else float("nan")

    return {
        "Total Return" : round(total  * 100, 2),
        "CAGR"         : round(cagr   * 100, 2),
        "Volatility"   : round(vol    * 100, 2),
        "Sharpe"       : round(sharpe,        3),
        "Max Drawdown" : round(max_dd  * 100, 2),
        "Calmar"       : round(calmar,         3),
    }
