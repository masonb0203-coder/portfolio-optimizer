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

    # A cash fund typed into the universe is reported and left out.
    box = at.sidebar.text_area[0]
    box.set_value("ASSET_01\nASSET_02\nASSET_03\nASSET_04\nbil").run()
    assert not at.exception, at.exception
    assert any("bil" in i.value and "cash" in i.value for i in at.sidebar.info)
    assert list(at.dataframe[0].value.index) == ["ASSET_01", "ASSET_02",
                                                 "ASSET_03", "ASSET_04"]
