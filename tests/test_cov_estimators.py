import numpy as np
import pandas as pd
import pytest

import cov_estimators as ce


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(11)
    return pd.DataFrame(rng.normal(0.0, 0.01, (500, 5)),
                        columns=list("ABCDE"))


def test_shrinkage_zero_is_t_divisor_sample_cov(returns):
    sigma, delta = ce.lw_constant_correlation(returns, shrinkage=0.0)
    x = returns.values - returns.values.mean(axis=0)
    sample_t = x.T @ x / len(x)
    np.testing.assert_allclose(sigma, sample_t, atol=1e-12)
    assert delta == 0.0


def test_shrinkage_one_is_constant_correlation_target(returns):
    sigma, _ = ce.lw_constant_correlation(returns, shrinkage=1.0)
    d = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(d, d)
    off = corr[~np.eye(len(d), dtype=bool)]
    np.testing.assert_allclose(off, off[0], atol=1e-10)


def test_estimated_intensity_in_unit_interval_and_scale_invariant(returns):
    _, delta = ce.lw_constant_correlation(returns)
    assert 0.0 <= delta <= 1.0
    _, delta_scaled = ce.lw_constant_correlation(returns * 5.0)
    assert np.isclose(delta, delta_scaled)


def test_result_is_psd_and_symmetric(returns):
    sigma, _ = ce.lw_constant_correlation(returns)
    np.testing.assert_allclose(sigma, sigma.T)
    assert np.linalg.eigvalsh(sigma).min() > -1e-12


def test_rejects_non_finite_and_degenerate_inputs(returns):
    bad = returns.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ce.lw_constant_correlation(bad)
    with pytest.raises(ValueError, match=">= 2 assets"):
        ce.lw_constant_correlation(returns.iloc[:, :1])
    with pytest.raises(ValueError, match=">= 2 observations"):
        ce.lw_constant_correlation(returns.iloc[:1])
    flat = returns.copy()
    flat["A"] = 0.0
    with pytest.raises(ValueError, match="zero variance"):
        ce.lw_constant_correlation(flat)


def test_lw_cc_cov_annualizes():
    rng = np.random.default_rng(2)
    r = pd.DataFrame(rng.normal(0.0, 0.01, (300, 4)))
    sigma_daily, _ = ce.lw_constant_correlation(r)
    np.testing.assert_allclose(ce.lw_cc_cov(r), sigma_daily * 252)
