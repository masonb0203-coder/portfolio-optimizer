"""Proves the Streamlit app loads and renders with the default (synthetic,
no-key, no-network) configuration."""

from pathlib import Path

import numpy as np
import pytest

import optimizer

ROOT = Path(__file__).resolve().parents[1]


def test_app_runs_without_exception(monkeypatch):
    apptest = pytest.importorskip("streamlit.testing.v1")

    def offline_equilibrium(cov_clean, tickers, mu_vec, rf):
        w = np.ones(len(tickers)) / len(tickers)
        return optimizer.bl_equilibrium_from_weights(cov_clean, w, mu_vec, rf)

    monkeypatch.setattr(optimizer, "bl_equilibrium", offline_equilibrium)
    at = apptest.AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Portfolio Optimizer"
