import numpy as np
import pandas as pd
import pytest

import data_providers as dp


TICKERS = ["ASSET_01", "ASSET_02", "ASSET_03", "ASSET_04"]


def test_synthetic_is_deterministic_and_positive():
    a = dp.SyntheticProvider(seed=7).get_prices(TICKERS, "2018-01-01", "2022-01-01")
    b = dp.SyntheticProvider(seed=7).get_prices(TICKERS, "2018-01-01", "2022-01-01")
    pd.testing.assert_frame_equal(a, b)
    assert (a > 0).all().all() and not a.isna().any().any()
    c = dp.SyntheticProvider(seed=8).get_prices(TICKERS, "2018-01-01", "2022-01-01")
    assert not np.allclose(a.values, c.values)


def test_synthetic_window_is_a_stable_slice():
    full = dp.SyntheticProvider(seed=7).get_prices(TICKERS, "2016-01-01", "2024-01-01")
    part = dp.SyntheticProvider(seed=7).get_prices(TICKERS, "2019-01-01", "2021-01-01")
    pd.testing.assert_frame_equal(part, full.loc[part.index])


def test_csv_provider_round_trip(tmp_path):
    panel = dp.SyntheticProvider(seed=1).get_prices(TICKERS, "2020-01-01", "2021-01-01")
    path = tmp_path / "prices.csv"
    panel.to_csv(path)
    out = dp.CSVProvider(str(path)).get_prices(TICKERS[:2], "2020-03-01", "2020-09-01")
    assert list(out.columns) == TICKERS[:2]
    assert out.index[0] >= pd.Timestamp("2020-03-01")
    assert out.index[-1] <= pd.Timestamp("2020-09-01")
    with pytest.raises(ValueError, match="missing ticker"):
        dp.CSVProvider(str(path)).get_prices(["NOPE"], "2020-01-01", "2021-01-01")


def test_eodhd_symbol_mapping():
    assert dp.eodhd_symbol("VTI") == "VTI.US"
    assert dp.eodhd_symbol("BRK.B") == "BRK-B.US"
    assert dp.eodhd_symbol("spy.us") == "SPY.US"


def test_eodhd_requires_token(monkeypatch):
    monkeypatch.delenv("EODHD_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="EODHD_API_TOKEN"):
        dp.EODHDProvider()


def test_eodhd_uses_adjusted_close_and_skips_failures(capsys):
    calls = []

    def fake_fetch(url):
        calls.append(url)
        if "BAD" in url:
            raise OSError("boom")
        return [{"date": "2024-01-02", "close": 1.0, "adjusted_close": 100.0},
                {"date": "2024-01-03", "close": 1.0, "adjusted_close": 101.0}]

    p = dp.EODHDProvider(token="T", fetch_json=fake_fetch)
    out = p.get_prices(["BRK.B", "BAD"], "2024-01-01", "2024-02-01")
    assert list(out.columns) == ["BRK.B"]
    np.testing.assert_allclose(out["BRK.B"].values, [100.0, 101.0])
    assert "BRK-B.US" in calls[0] and "api_token=T" in calls[0]
    assert "period=d" in calls[0]
    assert "BAD" in capsys.readouterr().err   # failure reported, URL not printed
    assert "api_token" not in capsys.readouterr().err


def test_clean_prices_drops_stale_columns():
    panel = dp.SyntheticProvider(seed=2).get_prices(TICKERS, "2020-01-01", "2021-01-01")
    panel.iloc[-30:, 0] = np.nan     # ASSET_01 goes dead 30 rows before the end
    out = dp.clean_prices(panel)
    assert "ASSET_01" not in out.columns
    assert not out.isna().any().any()


def test_make_provider_dispatch(tmp_path):
    assert isinstance(dp.make_provider("synthetic"), dp.SyntheticProvider)
    assert isinstance(dp.make_provider("csv", csv_path=str(tmp_path / "x.csv")),
                      dp.CSVProvider)
    with pytest.raises(ValueError, match="unknown provider"):
        dp.make_provider("nope")


@pytest.mark.parametrize("cash", [["BIL"], "BIL", ["bil.us"], ["SGOV", "bil"]])
def test_split_cash_ignores_case_and_exchange_suffix(cash):
    for name in ("BIL", "bil", "BIL.US"):
        assert dp.split_cash(["VTI", name, "BILS"], cash) == (["VTI", "BILS"], [name])


@pytest.mark.parametrize("cash", [None, []])
def test_split_cash_without_a_cash_list_keeps_everything(cash):
    assert dp.split_cash(["VTI", "BIL"], cash) == (["VTI", "BIL"], [])
