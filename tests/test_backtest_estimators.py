"""Covariance-estimator choice in the walk-forward engine, the equivalence
contract ragged.py's docstring names, and the offline BL prior."""

import numpy as np
import pandas as pd
import pytest

import optimizer
import ragged

BT = dict(train_days=252, rebal_days=63, transaction_cost=0.0005,
          max_weight=0.4, rf=0.04)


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
    w_mp = np.vstack([r["weights"] for r in mp_logs["Phase 3 — BL Π, cap"]])
    w_lw = np.vstack([r["weights"] for r in lw_logs["Phase 3 — BL Π, cap"]])
    assert not np.allclose(w_mp, w_lw)
    for w in w_lw:
        assert np.isclose(w.sum(), 1.0, atol=1e-6)
        assert (w <= 0.4 + 1e-9).all() and (w >= -1e-9).all()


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
