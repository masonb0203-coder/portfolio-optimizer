"""Covariance-estimator choice in the walk-forward engine, the equivalence
contract ragged.py's docstring names, the Phase 3 objective, and the offline
BL prior."""

import numpy as np
import pandas as pd
import pytest

import optimizer
import ragged

BT = dict(train_days=252, rebal_days=63, transaction_cost=0.0005,
          max_weight=0.4, rf=0.04)


P3 = "Phase 3 — BL Π, cap"


def weights(logs, label):
    return np.vstack([r["weights"] for r in logs[label]])


def make_panel(n_assets=6, n_rows=700, seed=1):
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(0.0004, 0.011, (n_rows, n_assets))
    px = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(px, index=pd.bdate_range("2021-01-04", periods=n_rows),
                        columns=[f"A{i}" for i in range(n_assets)])


def test_ragged_reproduces_rectangular_engine_on_shared_legs():
    """ragged.py:27-31: on a rectangular panel with min_train_obs <= the
    training window, the ragged engine reproduces optimizer.run_backtest on
    the five shared legs."""
    panel = make_panel()
    rect, _ = optimizer.run_backtest(panel, **BT)
    rag, _ = ragged.run_backtest_ragged(panel, **BT, min_train_obs=126)
    for label, pv in rect.items():
        pd.testing.assert_series_equal(rag[label], pv, check_exact=False,
                                       rtol=1e-10, atol=1e-12)


def test_default_estimator_is_mp_clip_unchanged():
    panel = make_panel()
    label = "Phase 3 — BL Π, cap"
    a, _ = ragged.run_backtest_ragged(panel, **BT, min_train_obs=126,
                                      include=(label,))
    b, _ = ragged.run_backtest_ragged(panel, **BT, min_train_obs=126,
                                      include=(label,), cov_estimator="mp_clip")
    pd.testing.assert_series_equal(a[label], b[label], check_exact=True)


def test_lw_cc_estimator_changes_only_the_cleaned_legs():
    panel = make_panel()
    mp, mp_logs = ragged.run_backtest_ragged(panel, **BT, min_train_obs=126)
    lw, lw_logs = ragged.run_backtest_ragged(panel, **BT, min_train_obs=126,
                                             cov_estimator="lw_cc")
    for label in ("Equal Weight", "Phase 1 — Raw Σ, hist μ", "A0 Buy-and-Hold"):
        pd.testing.assert_series_equal(mp[label], lw[label], check_exact=True)
    p2 = "Phase 2 — Σ_clean, hist μ"
    assert not np.allclose(weights(mp_logs, p2), weights(lw_logs, p2))


def test_phase3_holds_its_prior_when_the_cap_does_not_bind():
    """Black-Litterman without views: the max-Sharpe portfolio of rf + Π is the
    prior, whatever Σ estimator is used."""
    panel = make_panel()
    prior = []
    for i in range(BT["train_days"], len(panel) - 1, BT["rebal_days"]):
        window = panel.iloc[i - BT["train_days"]: i]
        prior.append(optimizer.inverse_variance_weights(
            optimizer.compute_stats(window)[2]))
    assert np.max(prior) < BT["max_weight"]
    for est in ragged.BACKTEST_ESTIMATORS:
        _, logs = ragged.run_backtest_ragged(panel, **BT, min_train_obs=126,
                                             include=(P3,), cov_estimator=est)
        np.testing.assert_allclose(weights(logs, P3), prior, atol=1e-4)


def test_phase3_uses_the_cleaned_covariance_when_the_cap_binds():
    panel = make_panel()
    # Two calm assets: their inverse-variance weight is far above the cap.
    steady = np.exp(np.log(panel[["A0", "A1"]] / 100.0) * 0.3) * 100.0
    panel[["A0", "A1"]] = steady
    # Correlate the rest so the two estimators disagree about them.
    panel["A3"] = np.sqrt(panel["A2"] * panel["A3"])
    kw = {**BT, "max_weight": 0.25, "min_train_obs": 126, "include": (P3,)}
    w = {est: weights(ragged.run_backtest_ragged(panel, **kw, cov_estimator=est)[1], P3)
         for est in ragged.BACKTEST_ESTIMATORS}
    assert not np.allclose(w["mp_clip"], w["lw_cc"], atol=1e-3)
    for m in w.values():
        np.testing.assert_allclose(m.sum(axis=1), 1.0, atol=1e-6)
        assert (m <= 0.25 + 1e-9).all() and (m >= -1e-9).all()
        np.testing.assert_allclose(m[:, :2], 0.25, atol=1e-6)


def test_phase3_does_not_chase_volatility_when_pi_is_below_rf():
    """Why the engines pass rf + Π: Π is an excess return, so a Π below rf is
    normal. Passing bare Π subtracts rf twice, every asset looks worse than
    cash, and the solve picks a high-volatility portfolio. (The engines' own
    call sites are covered by test_phase3_holds_its_prior_when_the_cap_does_not_bind,
    the equivalence test and test_run_optimization_phase3_is_in_total_returns.)"""
    vols = np.array([0.04, 0.05, 0.10, 0.20, 0.30])
    corr = np.full((5, 5), 0.3)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(vols, vols)
    prior = optimizer.inverse_variance_weights(cov)
    _, _, pi = optimizer.bl_equilibrium_from_weights(cov, prior, np.zeros(5), 0.04)
    assert pi.max() < 0.04
    w = optimizer._max_sharpe(0.04 + pi, cov, 5, 0.04, 1.0)
    np.testing.assert_allclose(w, prior, atol=1e-4)
    with pytest.warns(UserWarning, match="favours volatility"):
        wrong = optimizer._max_sharpe(pi, cov, 5, 0.04, 1.0)
    assert np.sqrt(wrong @ cov @ wrong) > 3 * np.sqrt(w @ cov @ w)


def test_inverse_variance_prior_warns_when_one_asset_looks_like_cash():
    with pytest.warns(UserWarning, match="cash_tickers"):
        optimizer.inverse_variance_weights(np.diag([0.0025, 0.15, 0.2]) ** 2)


def test_run_optimization_phase3_is_in_total_returns():
    res = optimizer.run_optimization(make_panel(n_rows=400), rf=0.04,
                                     max_weight=0.4, n_frontier=10,
                                     market_caps=False)
    p3 = res["phase3"]
    np.testing.assert_allclose(p3["w_msr"], res["w_mkt"], atol=1e-4)
    np.testing.assert_allclose(p3["msr_metrics"]["return"],
                               0.04 + p3["w_msr"] @ res["pi"])


def test_unknown_backtest_estimator_raises():
    with pytest.raises(ValueError, match="cov_estimator"):
        ragged.run_backtest_ragged(make_panel(), **BT, cov_estimator="nope")


def test_run_optimization_without_market_caps_makes_no_lookup(monkeypatch):
    calls = []        # count calls: an exception would be caught upstream
    monkeypatch.setattr(optimizer.yf, "Ticker", lambda t: calls.append(t))
    res = optimizer.run_optimization(make_panel(n_rows=400), rf=0.04,
                                     max_weight=0.4, n_frontier=10,
                                     market_caps=False)
    assert calls == []
    np.testing.assert_allclose(res["w_mkt"], np.full(6, 1 / 6))


def test_bl_equilibrium_survives_failed_lookups(monkeypatch):
    def offline(_t):
        raise OSError("no network")
    monkeypatch.setattr(optimizer.yf, "Ticker", offline)
    _, _, cov = optimizer.compute_stats(make_panel(n_rows=400))
    mu = np.zeros(6)
    with pytest.warns(UserWarning, match="market-cap lookup failed"):
        w, _, _ = optimizer.bl_equilibrium(cov, [f"A{i}" for i in range(6)], mu, 0.04)
    np.testing.assert_allclose(w, np.full(6, 1 / 6))


def test_one_failed_lookup_gives_equal_prior_not_a_zero_weight(monkeypatch):
    class Info:
        def __init__(self, t):
            if t == "A2":
                raise OSError("rate limited")
            self.info = {"marketCap": 10 * (int(t[1:]) + 1)}
    monkeypatch.setattr(optimizer.yf, "Ticker", Info)
    _, _, cov = optimizer.compute_stats(make_panel(n_rows=400))
    with pytest.warns(UserWarning, match="equal-weight prior"):
        w, _, _ = optimizer.bl_equilibrium(cov, [f"A{i}" for i in range(6)],
                                           np.zeros(6), 0.04)
    np.testing.assert_allclose(w, np.full(6, 1 / 6))
