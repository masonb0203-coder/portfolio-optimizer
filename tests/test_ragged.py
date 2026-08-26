import numpy as np
import pandas as pd
import pytest

import ragged


def make_panel(n_assets=6, n_rows=700, seed=1, late_col=None, late_rows=300):
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(0.0004, 0.011, (n_rows, n_assets))
    px = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
    panel = pd.DataFrame(px, index=pd.bdate_range("2021-01-04", periods=n_rows),
                         columns=[f"A{i}" for i in range(n_assets)])
    if late_col is not None:
        panel.iloc[:late_rows, late_col] = np.nan
    return panel


BT = dict(train_days=252, rebal_days=63, transaction_cost=0.0005,
          max_weight=0.4, rf=0.04, min_train_obs=126)


def test_erc_weights_equalize_risk_contributions():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(8, 8))
    cov = a @ a.T + 8 * np.eye(8)
    w = ragged.erc_weights(cov)
    rc = w * (cov @ w)
    rc = rc / rc.sum()
    np.testing.assert_allclose(rc, np.full(8, 1 / 8), atol=1e-4)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)


def test_erc_weights_respect_cap():
    cov = np.diag([0.5, 0.04, 0.04, 0.04])
    w = ragged.erc_weights(cov, max_weight=0.3)
    assert (w <= 0.3 + 1e-9).all() and np.isclose(w.sum(), 1.0, atol=1e-6)


def test_backtest_legs_aligned_and_normalized():
    curves, logs = ragged.run_backtest_ragged(make_panel(), **BT)
    assert "Equal Weight" in curves and ragged.ERC_LABEL in curves
    idx = None
    for pv in curves.values():
        assert not pv.isna().any()
        assert np.isclose(pv.iloc[0], 1.0)
        idx = pv.index if idx is None else idx
        assert pv.index.equals(idx)


def test_transaction_costs_only_reduce_wealth():
    panel = make_panel()
    label = "Phase 3 — BL Π, cap"
    free, _ = ragged.run_backtest_ragged(panel, **{**BT, "transaction_cost": 0.0},
                                         include=(label,))
    costly, _ = ragged.run_backtest_ragged(panel, **{**BT, "transaction_cost": 0.002},
                                           include=(label,))
    ratio = costly[label] / free[label]
    assert ratio.iloc[-1] < 1.0
    assert (np.diff(ratio.values) <= 1e-12).all()   # costs never add wealth


def test_late_inception_asset_is_admitted_not_extrapolated():
    panel = make_panel(late_col=0, late_rows=300)
    curves, _ = ragged.run_backtest_ragged(panel, **BT)
    for pv in curves.values():
        assert not pv.isna().any()


def test_unknown_include_label_raises():
    with pytest.raises(KeyError, match="unknown strategy label"):
        ragged.run_backtest_ragged(make_panel(), **BT, include=("nope",))
