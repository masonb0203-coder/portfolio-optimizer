import math

import numpy as np
import pandas as pd
import pytest

import engine_metrics as em


def test_annualized_sharpe_matches_manual():
    r = np.array([0.01, -0.005, 0.007, 0.002, -0.001] * 40)
    rf = 0.04
    excess = r - rf / 252
    manual = excess.mean() / excess.std(ddof=1) * math.sqrt(252)
    assert np.isclose(em.annualized_sharpe(r, 252, rf), manual)


def test_cagr_constant_return():
    r = np.full(252, 0.001)
    assert np.isclose(em.cagr(r, 252), 1.001 ** 252 - 1)


def test_max_drawdown_known_path():
    r = np.array([0.10, -0.50, 0.20])
    assert np.isclose(em.max_drawdown(r), -0.50)


def test_information_ratio_zero_for_identical_series():
    r = np.random.default_rng(0).normal(0.0005, 0.01, 300)
    assert math.isnan(em.information_ratio(r, r, 252))  # zero active std -> nan


def test_bootstrap_identical_series_ci_is_degenerate_zero():
    r = np.random.default_rng(1).normal(0.0005, 0.01, 400)
    lo, hi = em.block_bootstrap_sharpe_diff(r, r.copy(), 252, 0.0,
                                            n_boot=200, seed=0)
    assert lo == 0.0 == hi


def test_main_end_to_end(tmp_path, capsys):
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame({
        "period": pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d"),
        "optimizer": rng.normal(0.001, 0.01, n),
        "equal_weight": rng.normal(0.0004, 0.009, n),
        "oos": [0] * 50 + [1] * (n - 50),
    })
    path = tmp_path / "returns.csv"
    df.to_csv(path, index=False)
    rc = em.main(["--returns", str(path), "--periods-per-year", "252",
                  "--rf", "0.04", "--n-boot", "200"])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"{n - 50} out-of-sample (50 in-sample)" in out
    assert "SENTENCE:" in out
    assert "Sharpe ratio of" in out


def test_main_requires_columns(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"period": ["2022-01-03"], "optimizer": [0.01]}).to_csv(path,
                                                                         index=False)
    rc = em.main(["--returns", str(path), "--periods-per-year", "252"])
    assert rc == 2
    assert "missing column" in capsys.readouterr().err
