"""
ragged.py — Ragged-start-date support for the walk-forward engine
==================================================================
A universe may admit late-inception assets. ``optimizer.fetch_prices`` in
its default mode truncates the whole panel to the youngest asset's first
print, which would gut a long back-test. This module provides the NaN-aware
counterparts instead — WITHOUT touching the existing rectangular engine.

Semantics of a "ragged" panel: prices are forward-filled, so a column is
NaN strictly BEFORE its first print and real from then on. All functions
here assume (and preserve) that leading-NaN-only shape.

Public API
----------
log_returns_ragged(prices)                       → pd.DataFrame (keeps NaN)
compute_stats_ragged(prices, trading_days)       → (log_returns, mu, cov)
    # mu per-column on its own history; cov PAIRWISE-complete (may be
    # slightly non-PSD)
run_backtest_ragged(prices, train_days, rebal_days, transaction_cost,
                    max_weight, rf, trading_days, min_train_obs,
                    include, eligible, cov_estimator)
    → (results, rebal_logs)   # optimizer.run_backtest's 5 strategy labels
                              # + the ERC delivery leg (ERC_LABEL)
    # eligible: optional per-rebalance selectability mask
    # {rebalance Timestamp: tuple of tickers} — dynamic re-selection support

Equivalence contract (tested in tests/test_backtest_estimators.py): on a fully
rectangular panel with min_train_obs ≤ the realized training-window
length, ``run_backtest_ragged`` reproduces ``optimizer.run_backtest``
on the five shared legs — same trades, same equity curves, to
floating-point rounding (the test allows rtol 1e-10). The
ragged engine is a strict generalization, not a re-implementation of the
math. The sixth leg, "Phase 4 — ERC", exists only here:
an Equal-Risk-Contribution delivery layer that actually carries the
diversification the selector chose. (Max-Sharpe on the BL prior returns that
prior, the inverse-variance portfolio, until a position cap binds.)
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import optimizer
from optimizer import TRADING_DAYS

# Delivery leg added by this module. The label deliberately
# does not exist in optimizer.run_backtest — the equivalence contract
# covers the five shared legs only.
ERC_LABEL = "Phase 4 — ERC"

# Covariance estimators the walk-forward engine accepts. "mp_clip" is the
# historical behavior and stays the default, so existing callers are
# bit-identical; "lw_cc" is the Ledoit-Wolf constant-correlation estimator
# that ``optimizer.run_optimization`` already offers.
BACKTEST_ESTIMATORS = ("mp_clip", "lw_cc")


def _clean_train_cov(cov_train, train_log_ret, n_live, T_train,
                     estimator, trading_days):
    """Training-window Σ for the cleaned legs (p2, p3, erc)."""
    if estimator == "mp_clip":
        cov_c, _ = optimizer.pca_clean_cov(cov_train, n_live, T_train)
        return cov_c
    if estimator == "lw_cc":
        if n_live < 2:          # LW-CC needs >= 2 assets; nothing to shrink
            return cov_train
        import cov_estimators   # lazy, mirrors optimizer.run_optimization
        sigma, _ = cov_estimators.lw_constant_correlation(train_log_ret)
        return sigma * trading_days
    raise ValueError(f"unknown cov_estimator {estimator!r}; expected one of "
                     f"{BACKTEST_ESTIMATORS}.")


# ── 1. NaN-aware statistics ───────────────────────────────────────────────────

def log_returns_ragged(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns of a ragged price panel, PRESERVING leading NaNs.

    A column's first valid return appears one row after its first valid
    price; before that it is NaN. Rows that are NaN for every column
    (only the very first row, given leading-NaN-only panels) are dropped.
    """
    rets = np.log(prices / prices.shift(1))
    return rets.dropna(how="all")


def compute_stats_ragged(
    prices: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """NaN-aware analogue of ``optimizer.compute_stats``.

    - ``mu_vec``: each column's mean log return over ITS OWN available
      history, annualised.
    - ``cov_mat``: PAIRWISE-complete sample covariance (pandas ``.cov()``),
      annualised. Each entry uses the overlap of the two columns involved.
      A pairwise matrix is not guaranteed positive semi-definite; consumers
      that need PSD must repair it or clip its eigenvalues.
      Entries are NaN only for pairs with < 2 overlapping observations.
    """
    log_returns = log_returns_ragged(prices)
    mu_vec = log_returns.mean().values * trading_days
    cov_mat = log_returns.cov().values * trading_days
    return log_returns, mu_vec, cov_mat


# ── 2. Ragged walk-forward backtest ───────────────────────────────────────────

def _live_columns(
    train_slice: pd.DataFrame,
    prices_at_rebal: np.ndarray,
    min_train_obs: int,
) -> list[int]:
    """Column indices eligible for weight at this rebalance: the asset must
    have a valid price at the rebalance date AND at least ``min_train_obs``
    non-NaN PRICES inside the training window. Assets failing either test
    get exactly zero weight until a later rebalance admits them.

    ``min_train_obs`` counts trailing price-days (not returns): N non-NaN
    prices yield N-1 return observations after differencing, so a freshly
    admitted asset estimates on ``min_train_obs - 1`` returns. This mirrors
    the rectangular engine exactly (``optimizer._backtest_single`` trains on
    ``train_days`` prices → ``train_days - 1`` returns), which is what keeps
    the two engines equivalent when ``min_train_obs <= train_days``."""
    counts = train_slice.count().values
    return [
        j for j in range(train_slice.shape[1])
        if counts[j] >= min_train_obs and np.isfinite(prices_at_rebal[j])
    ]


_ERC_FALLBACK_WARNED = False  # warn once per process, not once per rebalance


def _cap_project(w: np.ndarray, cap: float) -> np.ndarray:
    """Project a nonnegative weight vector onto {Σw = 1, 0 ≤ w ≤ cap} by
    capping the over-cap names and redistributing the excess pro rata over
    the rest. Deterministic, terminates in ≤ n passes (the capped set only
    grows). Caller guarantees feasibility (n·cap ≥ 1)."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    w = w / w.sum()
    for _ in range(len(w)):
        over = w > cap
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over
        if not free.any() or w[free].sum() <= 0:
            break                       # n·cap == 1 exactly: all at the cap
        w[free] *= 1.0 + excess / w[free].sum()
    return w


def _erc_weights(cov: np.ndarray, n: int, max_weight: float) -> np.ndarray:
    """Equal-Risk-Contribution weights on a (cleaned) covariance matrix.

    Minimizes ``Σ_i (RC_i − 1/n)²`` with ``RC_i = w_i(Σw)_i / (wᵀΣw)``
    subject to ``Σw = 1`` and ``0 ≤ w_i ≤ max_weight`` via SLSQP (the
    codebase idiom — see ``optimizer._max_sharpe``) with an analytic
    gradient. That objective is non-convex and SLSQP can stall in a wrong
    basin from a cold start, so the start point is itself solved for:
    inverse-vol weights seed the CONVEX log-barrier formulation
    ``min ½yᵀΣy − (1/n)Σᵢ log yᵢ`` (Maillard/Roncalli/Teïletche — its
    unique optimum has exactly equal risk contributions), whose normalized,
    cap-projected solution then seeds the capped polish. Everything is
    deterministic; empirically the polished solution equalizes normalized
    RCs to ~1e-8 whenever the cap does not bind.

    On solver failure the fallback is the deterministic start point —
    the barrier solution when stage one succeeded, else inverse-vol —
    cap-projected so the advertised cap survives even the degenerate path,
    and warned ONCE per process on stderr.

    Feasibility (``n·max_weight ≥ 1``) is the caller's contract — the
    engine's cap-and-cash branch handles the infeasible case before this
    function is reached, mirroring the p3 leg.
    """
    global _ERC_FALLBACK_WARNED

    if n == 1:
        return np.ones(1)

    # Rescale for conditioning only: normalized RCs and the argmin are
    # invariant to a scalar multiple of Σ.
    scale = float(np.diag(cov).mean())
    cov = cov / scale if scale > 0 else cov
    # Zero-variance guard (constant synthetic series): inverse-vol on a
    # floored vol. Real cleaned return covariances never hit this.
    vols = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    w0 = 1.0 / vols
    w0 /= w0.sum()
    target = 1.0 / n

    # Stage 1: convex barrier problem. At its optimum y·(Σy) = target
    # elementwise, so y/Σy is the exact uncapped ERC portfolio.
    y0 = w0 / np.sqrt(max(float(w0 @ cov @ w0), 1e-18))

    def barrier(y):
        return (0.5 * float(y @ cov @ y) - target * float(np.log(y).sum()),
                cov @ y - target / y)

    res1 = minimize(barrier, y0, method="SLSQP", jac=True,
                    bounds=tuple((1e-10, None) for _ in range(n)),
                    options={"ftol": 1e-14, "maxiter": 1000})
    y = res1.x
    if np.isfinite(y).all() and (y > 0).all():
        x0 = _cap_project(y / y.sum(), max_weight)
    else:
        x0 = _cap_project(w0, max_weight)

    # Stage 2: the spec objective under the cap, polished from x0.
    def objective(w):
        m = cov @ w
        s = float(w @ m)
        if s <= 0 or not np.isfinite(s):
            # Off the PSD manifold (cannot happen with pca-cleaned Σ):
            # flat, finite penalty keeps SLSQP from crashing.
            return 1.0, np.zeros(n)
        rc = w * m / s                      # normalized risk contributions
        d = rc - target
        jac = (np.diag(m) + w[:, None] * cov) / s \
            - 2.0 * np.outer(w * m, m) / s**2
        return float(d @ d), 2.0 * (jac.T @ d)

    res2 = minimize(objective, x0, method="SLSQP", jac=True,
                    bounds=tuple((0.0, max_weight) for _ in range(n)),
                    constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                  "jac": lambda w: np.ones(n)}],
                    options={"ftol": 1e-16, "maxiter": 1000})
    w = res2.x
    # Accept by achieved objective and feasibility, not the success flag:
    # near an exact optimum SLSQP can report "positive directional
    # derivative for linesearch" while holding an excellent iterate.
    ok = (np.isfinite(w).all()
          and abs(w.sum() - 1.0) <= 1e-6
          and (w >= -1e-9).all() and (w <= max_weight + 1e-9).all()
          and objective(w)[0] <= objective(x0)[0] + 1e-18)
    if ok:
        return np.clip(w, 0.0, max_weight)

    if not _ERC_FALLBACK_WARNED:
        print(f"[ragged] SLSQP failed in _erc_weights ({res2.message}); "
              "falling back to the cap-projected start point (further "
              "failures silent).", file=sys.stderr)
        _ERC_FALLBACK_WARNED = True
    return x0


def erc_weights(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    """Public prospective Equal-Risk-Contribution weights on a (cleaned)
    covariance matrix — the app's Phase-4 delivery surface.

    Runs the same cap-feasibility check as the optimizer's solvers
    (``optimizer._check_cap_feasible``, loud on n·cap < 1), then delegates
    to ``_erc_weights``. The backtest engines keep calling the private
    directly; this wrapper exists so app code never touches a private.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    optimizer._check_cap_feasible(n, max_weight)
    return _erc_weights(cov, n, max_weight)


def _backtest_single_ragged(
    prices: pd.DataFrame,
    strategy: str,
    train_days: int,
    rebal_days: int,
    tc: float,
    max_weight: float,
    rf: float,
    trading_days: int = TRADING_DAYS,
    min_train_obs: int = TRADING_DAYS,
    bench_col: int = 0,
    eligible: dict | None = None,
    cov_estimator: str = "mp_clip",
) -> tuple[pd.Series, list[dict]]:
    """Rolling out-of-sample backtest for one strategy on a RAGGED panel.

    Mirrors ``optimizer._backtest_single`` line for line, with one
    extension: at each rebalance only "live" columns (see ``_live_columns``)
    participate in estimation and receive weight; everything else is pinned
    to exactly 0. Training statistics for the live subset are computed on
    ``dropna()`` of that subset — i.e. the overlap window truncated to the
    youngest live asset — which is ≥ min_train_obs prices (min_train_obs - 1
    returns) by construction, so a newly admitted young asset shortens the
    estimation window for that rebalance rather than being extrapolated.

    ``eligible`` (dynamic re-selection) is an optional map
    ``{rebalance Timestamp: iterable of tickers}`` of the names SELECTABLE
    at each rebalance. Participating columns at a rebalance are then
    ``_live_columns(...) ∩ eligible[date]``; everything else is pinned to
    exactly 0 — the young-asset mechanism, generalized. Universe switches
    need no cost logic of their own: exits go to 0 and entries come from 0
    inside the ordinary ``0.5·Σ|Δw|`` turnover line below. The schedule
    must cover EVERY rebalance date the engine visits and may only name
    panel columns — anything else raises ``KeyError`` (a schedule that does
    not mirror the engine is a wiring bug, not a preference). ``None``
    (default) = all columns always eligible = the default behavior.

    strategy options: 'p1' | 'p2' | 'p3' | 'erc' | 'equal' | 'vti_bh'
    ``bench_col`` is the column the 'vti_bh' leg holds — resolved by the
    caller so the strategy label always names the asset actually held.
    Like the rectangular engine, the 'p3' leg anchors its BL prior on
    training-window inverse-variance weights (point-in-time; market caps
    are only observable as of today and would leak the future).
    """
    n         = prices.shape[1]
    tickers   = list(prices.columns)
    all_dates = prices.index
    N         = len(all_dates)
    col_of    = {t: j for j, t in enumerate(tickers)}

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
        # Training window + live mask
        train_prices = prices.iloc[rebal_idx - train_days : rebal_idx]
        live = _live_columns(train_prices, prices.iloc[rebal_idx].values, min_train_obs)

        # Selectability mask: live ∩ eligible[date]. Loud
        # failure on a schedule hole or an off-panel name — see docstring.
        if eligible is not None:
            date = all_dates[rebal_idx]
            if date not in eligible:
                raise KeyError(
                    f"eligible has no entry for rebalance date {date} — the "
                    "eligibility schedule must cover every engine rebalance "
                    "(range(train_days, N-1, rebal_days))."
                )
            unknown = [t for t in eligible[date] if t not in col_of]
            if unknown:
                raise KeyError(
                    f"eligible[{date}] names columns not in the panel: "
                    f"{unknown}"
                )
            allowed = {col_of[t] for t in eligible[date]}
            live = [j for j in live if j in allowed]

        if not live:
            new_w = np.zeros(n)                      # degenerate: sit in cash
        else:
            sub           = train_prices.iloc[:, live].dropna()
            train_log_ret = np.log(sub / sub.shift(1)).dropna()
            T_train       = len(train_log_ret)
            mu_train      = train_log_ret.mean().values * trading_days
            cov_train     = train_log_ret.cov().values  * trading_days
            n_live        = len(live)

            # Compute new weights on the live subset
            if strategy == "equal":
                w_live = np.ones(n_live) / n_live

            elif strategy == "vti_bh":
                w_live = np.zeros(n_live)
                target = bench_col if bench_col in live else live[0]
                w_live[live.index(target)] = 1.0

            elif strategy == "p1":
                w_live = optimizer._max_sharpe(mu_train, cov_train, n_live, rf, 1.0)

            elif strategy == "p2":
                cov_c  = _clean_train_cov(cov_train, train_log_ret, n_live,
                                          T_train, cov_estimator, trading_days)
                w_live = optimizer._max_sharpe(mu_train, cov_c, n_live, rf, 1.0)

            elif strategy == "p3":
                if n_live * max_weight < 1.0:
                    # Too few live assets to sum to 1 under the cap: hold the
                    # cap on each and leave the remainder in cash (the same
                    # convention as the no-live-assets branch) rather than
                    # silently exceeding the advertised cap.
                    w_live = np.full(n_live, max_weight)
                else:
                    cov_c          = _clean_train_cov(cov_train, train_log_ret, n_live,
                                                      T_train, cov_estimator, trading_days)
                    w_prior        = optimizer.inverse_variance_weights(cov_train)
                    _, _, pi_train = optimizer.bl_equilibrium_from_weights(
                        cov_c, w_prior, mu_train, rf)
                    # Π is an excess return; _max_sharpe subtracts rf itself.
                    w_live         = optimizer._max_sharpe(rf + pi_train, cov_c, n_live, rf, max_weight)

            elif strategy == "erc":
                if n_live * max_weight < 1.0:
                    # Same cap-and-cash convention as the p3 branch: too few
                    # live assets to sum to 1 under the cap → hold the cap on
                    # each, remainder in cash.
                    w_live = np.full(n_live, max_weight)
                else:
                    # Same training-window cleaned covariance the p3 leg
                    # uses (reuse the estimation path, change only the
                    # weighting objective).
                    cov_c  = _clean_train_cov(cov_train, train_log_ret, n_live,
                                              T_train, cov_estimator, trading_days)
                    w_live = _erc_weights(cov_c, n_live, max_weight)

            else:
                w_live = np.ones(n_live) / n_live

            new_w       = np.zeros(n)
            new_w[live] = w_live

        # Transaction cost on turnover
        turnover  = 0.5 * np.sum(np.abs(new_w - current_weights))
        pv       *= 1 - tc * turnover

        # Test window. ffill bridges mid-segment gaps (fetch_prices only
        # fills up to 5 rows) so a HELD asset's move across a longer halt is
        # captured on the resume day instead of being lost to a NaN ratio;
        # leading NaNs (asset not yet listed) have no prior value to fill
        # from and stay NaN — those columns hold exactly 0 weight.
        next_idx   = rebal_indices[k + 1] if k + 1 < len(rebal_indices) else N - 1
        test_slice = prices.iloc[rebal_idx : next_idx + 1].ffill()

        rebal_log.append({
            "date"    : all_dates[rebal_idx],
            "weights" : new_w.copy(),
            "turnover": turnover,
            "n_live"  : len(live),
        })

        pv_dict[test_slice.index[0]] = pv
        w = new_w.copy()

        for j in range(1, len(test_slice)):
            date        = test_slice.index[j]
            simple_rets = (test_slice.iloc[j].values / test_slice.iloc[j - 1].values) - 1.0
            # NaN only where an asset is not yet listed (or lists mid-
            # segment) — those columns hold exactly 0 weight, so zeroing
            # the return leaves pv and the weight drift untouched.
            simple_rets = np.nan_to_num(simple_rets, nan=0.0, posinf=0.0, neginf=0.0)
            port_ret      = float(w @ simple_rets)
            pv           *= 1.0 + port_ret
            pv_dict[date] = pv
            # Drift weights by dividing by PORTFOLIO growth, not w.sum():
            # identical when fully invested (w sums to 1, so the drifted
            # w.sum() IS 1 + port_ret), but w.sum() silently re-invests the
            # cash of a partial-cash vector (the p3 cap-and-cash branch)
            # after one day, breaching the advertised cap.
            growth = 1.0 + port_ret
            w = w * (1.0 + simple_rets) / growth if growth > 0 else np.zeros(n)

        current_weights = w

    pv_series = pd.Series(pv_dict).sort_index()
    pv_series = pv_series / pv_series.iloc[0]
    return pv_series, rebal_log


def run_backtest_ragged(
    prices: pd.DataFrame,
    train_days: int,
    rebal_days: int,
    transaction_cost: float,
    max_weight: float,
    rf: float,
    trading_days: int = TRADING_DAYS,
    min_train_obs: int = TRADING_DAYS,
    include: tuple[str, ...] | None = None,
    eligible: dict | None = None,
    cov_estimator: str = "mp_clip",
) -> tuple[dict, dict]:
    """Ragged-panel counterpart of ``optimizer.run_backtest``: its five
    strategy labels plus the ERC delivery leg (``ERC_LABEL``),
    same alignment and renormalisation, NaN-aware engine.

    ``min_train_obs`` is the admission threshold: an asset enters the
    investable set at the first rebalance where its training window holds
    at least that many observations (default one year).

    ``include`` restricts which strategy legs are actually run. Default
    (``None``) runs all six. Callers that consume a subset can pass it
    to skip the discarded SLSQP solves. Unknown labels raise ``KeyError``.

    ``eligible`` is the optional per-rebalance selectability
    schedule ``{rebalance Timestamp: iterable of tickers}``, applied
    IDENTICALLY to every leg (see ``_backtest_single_ragged``). ``None``
    keeps all columns always eligible — bit-identical to prior behavior.

    The buy-and-hold leg holds VTI when present, otherwise the first
    column, and its label names the asset actually held.

    ``cov_estimator`` selects the cleaned Σ of the p2, p3 and ERC legs at
    every rebalance: ``"mp_clip"`` (default, Marchenko-Pastur clipping, the
    historical behavior) or ``"lw_cc"`` (Ledoit-Wolf constant correlation).
    The p1, equal-weight and buy-and-hold legs do not use it.
    """
    if cov_estimator not in BACKTEST_ESTIMATORS:
        raise ValueError(f"unknown cov_estimator {cov_estimator!r}; expected "
                         f"one of {BACKTEST_ESTIMATORS}.")
    tickers      = list(prices.columns)
    bench_ticker = "VTI" if "VTI" in tickers else tickers[0]
    bench_col    = tickers.index(bench_ticker)

    strategies = {
        "Phase 1 — Raw Σ, hist μ"      : ("p1",     1.0),
        "Phase 2 — Σ_clean, hist μ"    : ("p2",     1.0),
        "Phase 3 — BL Π, cap"          : ("p3",     max_weight),
        ERC_LABEL                       : ("erc",    max_weight),
        "Equal Weight"                  : ("equal",  1.0),
        f"{bench_ticker} Buy-and-Hold"  : ("vti_bh", 1.0),
    }

    if include is not None:
        unknown = [lbl for lbl in include if lbl not in strategies]
        if unknown:
            raise KeyError(
                f"run_backtest_ragged: unknown strategy label(s) {unknown}; "
                f"available: {list(strategies)}"
            )
        strategies = {lbl: strategies[lbl] for lbl in include}

    results    = {}
    rebal_logs = {}

    for label, (code, cap) in strategies.items():
        pv, log = _backtest_single_ragged(
            prices        = prices,
            strategy      = code,
            train_days    = train_days,
            rebal_days    = rebal_days,
            tc            = transaction_cost,
            max_weight    = cap,
            rf            = rf,
            trading_days  = trading_days,
            min_train_obs = min_train_obs,
            bench_col     = bench_col,
            eligible      = eligible,
            cov_estimator = cov_estimator,
        )
        results[label]    = pv
        rebal_logs[label] = log

    # Align to common date range and re-normalise
    common_start = max(pv.index[0] for pv in results.values())
    common_end   = min(pv.index[-1] for pv in results.values())
    results = {k: v[common_start:common_end] for k, v in results.items()}
    results = {k: v / v.iloc[0] for k, v in results.items()}

    return results, rebal_logs
