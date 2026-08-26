"""
cov_estimators.py — selectable covariance estimators.

Contains the Ledoit-Wolf CONSTANT-CORRELATION shrinkage estimator, a direct
port of Ledoit & Wolf's ``covCor.m`` ("Honey, I Shrunk the Sample Covariance
Matrix", J. Portfolio Management 2004a; asymptotics in 2003).

Why a port and not a library
----------------------------
PyPortfolioOpt pulls cvxpy, a solver stack this repo does not otherwise use
(the optimisers are scipy SLSQP). The port is ~40 lines of arithmetic and is
testable against the published algorithm's own invariants.

**NOT sklearn.** ``sklearn.covariance.LedoitWolf`` shrinks toward a SCALED
IDENTITY (Ledoit-Wolf 2004b). That is a different estimator with a different
target. Using it here would silently answer a different question.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from optimizer import TRADING_DAYS

__all__ = ["lw_constant_correlation", "lw_cc_cov"]


def lw_constant_correlation(
    returns: pd.DataFrame | np.ndarray,
    *,
    shrinkage: float | None = None,
) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf constant-correlation shrinkage of the sample covariance.

    Port of ``covCor.m``. Returns ``(sigma_hat, delta)`` on the SAME scale as
    the input returns — annualise at the call site.

    Algorithm
    ---------
    De-mean; ``S = X'X / T`` (LW's divisor is T, not T-1 — see Notes).
    The target ``F`` carries the sample variances on its diagonal and the
    average sample correlation ``rBar`` on every off-diagonal:

        F_ij = rBar * sqrt(S_ii * S_jj)   (i != j),   F_ii = S_ii

    The optimal intensity is ``delta = max(0, min(1, (pi - rho) / gamma / T))``:

        pi    = sum_ij AsyVar(sqrt(T) S_ij)                    [dispersion]
        rho   = sum_ij AsyCov(sqrt(T) S_ij, sqrt(T) F_ij)      [covariance with target]
        gamma = ||S - F||_F^2                                  [target misspecification]

    with, writing ``theta_ij = E[x_i^3 x_j]/T - S_ii S_ij``,

        rho = sum_i AsyVar(S_ii) + rBar * sum_{i != j} sqrt(S_jj/S_ii) theta_ij

    Result: ``sigma_hat = delta * F + (1 - delta) * S``.

    Pass ``shrinkage`` to fix the intensity (for tests and limiting cases);
    ``None`` computes it.

    Notes
    -----
    - **PSD by construction** for ``rBar >= 0``: a convex combination of a PSD
      sample covariance and a PSD constant-correlation target.
    - **The T divisor is LW's, not pandas'.** ``DataFrame.cov()`` uses T-1.
      The gap is O(1/T) and vanishes into the shrinkage, but it means
      ``lw_constant_correlation(x, shrinkage=0)`` returns the T-divisor sample
      covariance, NOT ``x.cov()``. Pinned by test.
    - **delta is scale-invariant**: pi, rho and gamma are all fourth-order in
      the returns, so scaling the input (e.g. annualising before instead of
      after) leaves the intensity unchanged. Pinned by test.
    """
    x = returns.values if isinstance(returns, pd.DataFrame) else np.asarray(returns)
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"returns must be 2-D (T, n); got shape {x.shape}.")
    T, n = x.shape
    if n < 2:
        raise ValueError(f"constant correlation needs >= 2 assets, got {n}.")
    if T < 2:
        raise ValueError(f"need >= 2 observations, got {T}.")
    if not np.isfinite(x).all():
        raise ValueError(
            "lw_constant_correlation: non-finite returns. This estimator needs "
            "a rectangular panel — a pairwise-complete covariance would give "
            "each entry a different effective sample and break the shrinkage "
            "asymptotics."
        )

    x = x - x.mean(axis=0)
    sample = (x.T @ x) / T

    var = np.diag(sample).copy()
    if (var <= 0).any():
        raise ValueError("lw_constant_correlation: an asset has zero variance.")
    sqrtvar = np.sqrt(var)
    outer = np.outer(sqrtvar, sqrtvar)

    # rBar: average off-diagonal sample correlation.
    corr = sample / outer
    r_bar = (corr.sum() - n) / (n * (n - 1))

    prior = r_bar * outer
    np.fill_diagonal(prior, var)

    if shrinkage is None:
        # pi-hat: summed asymptotic variance of the sample covariances.
        y = x ** 2
        phi_mat = (y.T @ y) / T - sample ** 2
        phi = phi_mat.sum()

        # rho-hat: diagonal terms plus the target's estimation covariance.
        term1 = ((x ** 3).T @ x) / T
        theta = term1 - var[:, None] * sample          # theta_ij = AsyCov(S_ij, S_ii)
        np.fill_diagonal(theta, 0.0)
        rho = np.trace(phi_mat) + r_bar * (np.outer(1.0 / sqrtvar, sqrtvar) * theta).sum()

        # gamma-hat: how wrong the target is.
        gamma = float(((sample - prior) ** 2).sum())

        delta = 0.0 if gamma <= 0 else float(np.clip((phi - rho) / gamma / T, 0.0, 1.0))
    else:
        delta = float(shrinkage)
        if not 0.0 <= delta <= 1.0:
            raise ValueError(f"shrinkage must be in [0, 1], got {delta}.")

    sigma = delta * prior + (1.0 - delta) * sample
    sigma = (sigma + sigma.T) / 2.0
    return sigma, delta


def lw_cc_cov(log_returns: pd.DataFrame, trading_days: int = TRADING_DAYS) -> np.ndarray:
    """Annualised LW-CC covariance (convenience wrapper)."""
    sigma, _ = lw_constant_correlation(log_returns)
    return sigma * trading_days
