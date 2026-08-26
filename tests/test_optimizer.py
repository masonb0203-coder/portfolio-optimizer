import numpy as np
import pandas as pd
import pytest

import optimizer


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(3)
    log_ret = rng.normal(0.0004, 0.012, (900, 6))
    px = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(px, index=pd.bdate_range("2020-01-02", periods=900),
                        columns=[f"A{i}" for i in range(6)])


@pytest.fixture
def offline_equilibrium(monkeypatch):
    """Replace the market-cap fetch with an equal-weight anchor (no network)."""
    def fake(cov_clean, tickers, mu_vec, rf):
        w = np.ones(len(tickers)) / len(tickers)
        return optimizer.bl_equilibrium_from_weights(cov_clean, w, mu_vec, rf)
    monkeypatch.setattr(optimizer, "bl_equilibrium", fake)


def test_compute_stats_annualization(prices):
    log_ret, mu, cov = optimizer.compute_stats(prices)
    assert log_ret.shape == (len(prices) - 1, prices.shape[1])
    np.testing.assert_allclose(mu, log_ret.mean().values * 252)
    np.testing.assert_allclose(cov, log_ret.cov().values * 252)


def test_pca_clean_cov_psd_symmetric_trace(prices):
    _, _, cov = optimizer.compute_stats(prices)
    clean, info = optimizer.pca_clean_cov(cov, cov.shape[0], len(prices) - 1)
    np.testing.assert_allclose(clean, clean.T)
    assert np.linalg.eigvalsh(clean).min() > -1e-12
    assert np.isclose(np.trace(clean), np.trace(cov))
    assert info["n_signal"] + info["n_noise"] == cov.shape[0]


def test_max_sharpe_respects_constraints(prices):
    _, mu, cov = optimizer.compute_stats(prices)
    w = optimizer._max_sharpe(mu, cov, len(mu), rf=0.04, max_weight=0.3)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert (w >= -1e-9).all() and (w <= 0.3 + 1e-9).all()


def test_infeasible_cap_raises(prices):
    _, mu, cov = optimizer.compute_stats(prices)
    with pytest.raises(ValueError, match="infeasible"):
        optimizer._max_sharpe(mu, cov, len(mu), rf=0.04, max_weight=0.1)


def test_min_variance_beats_equal_weight_vol(prices):
    _, _, cov = optimizer.compute_stats(prices)
    n = cov.shape[0]
    w_mvp = optimizer._min_variance(cov, n)
    w_eq = np.ones(n) / n
    assert np.sqrt(w_mvp @ cov @ w_mvp) <= np.sqrt(w_eq @ cov @ w_eq) + 1e-12


def test_bl_equilibrium_from_weights_formula(prices):
    _, mu, cov = optimizer.compute_stats(prices)
    w = optimizer.inverse_variance_weights(cov)
    w_out, delta, pi = optimizer.bl_equilibrium_from_weights(cov, w, mu, rf=0.04)
    assert 1.0 <= delta <= 5.0
    np.testing.assert_allclose(pi, delta * cov @ w)
    np.testing.assert_allclose(w_out, w)


def test_inverse_variance_weights_properties():
    cov = np.diag([0.04, 0.01, 0.09])
    w = optimizer.inverse_variance_weights(cov)
    assert np.isclose(w.sum(), 1.0)
    assert w[1] > w[0] > w[2]
    w_bad = optimizer.inverse_variance_weights(np.diag([np.nan, -1.0, 0.0]))
    np.testing.assert_allclose(w_bad, np.ones(3) / 3)


def test_sigma_hash_detects_any_change(prices):
    _, _, cov = optimizer.compute_stats(prices)
    h = optimizer.sigma_hash(cov)
    assert h == optimizer.sigma_hash(cov.copy())
    bumped = cov.copy()
    bumped[0, 0] *= 1.0 + 1e-12
    assert optimizer.sigma_hash(bumped) != h
    optimizer.assert_sigma_unchanged(cov, h, "test")
    with pytest.raises(AssertionError, match="invariant violated"):
        optimizer.assert_sigma_unchanged(bumped, h, "test")


@pytest.mark.parametrize("estimator", ["lw_cc", "mp_clip"])
def test_run_optimization_both_estimators(prices, offline_equilibrium, estimator):
    res = optimizer.run_optimization(prices, rf=0.04, max_weight=0.4,
                                     cov_estimator=estimator)
    assert res["cov_estimator"] == estimator
    assert "phase3v" not in res            # investor views are not in this build
    for phase in ("phase1", "phase2", "phase3"):
        w = res[phase]["w_msr"]
        assert np.isclose(w.sum(), 1.0, atol=1e-6)
    np.testing.assert_allclose(res["pi"], res["delta"] * res["cov_clean"] @ res["w_mkt"])
    assert res["sigma_id"] == optimizer.sigma_hash(res["cov_clean"])


def test_run_optimization_unknown_estimator_raises(prices, offline_equilibrium):
    with pytest.raises(ValueError, match="cov_estimator"):
        optimizer.run_optimization(prices, rf=0.04, cov_estimator="nope")
