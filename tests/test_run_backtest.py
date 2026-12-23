"""tools/run_backtest.py end to end on synthetic and CSV data (no network)."""

import json

import pandas as pd
import yaml

import data_providers as dp
import run_backtest

TICKERS = [f"ASSET_{i:02d}" for i in range(1, 7)]


def write_cfg(tmp_path, **over):
    cfg = {"provider": "synthetic", "csv_path": "", "seed": 7,
           "tickers": TICKERS, "lookback_years": 3, "rf": 0.04,
           "max_weight": 0.4, "cov_estimator": "lw_cc",
           "backtest": {"train_days": 252, "rebal_days": 63,
                        "transaction_cost": 0.0005, "min_train_obs": 126}}
    cfg.update(over)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_synthetic_run_writes_returns_and_provenance(tmp_path):
    cfg = write_cfg(tmp_path)
    out = tmp_path / "out"
    rc = run_backtest.main(["--config", str(cfg), "--out", str(out),
                            "--end", "2024-06-28", "--estimators", "lw_cc",
                            "mp_clip", "--no-metrics"])
    assert rc == 0
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["provider"] == "synthetic"
    assert prov["panel_rows"] == 3 * 252
    assert prov["panel_last"] <= "2024-06-28"
    for est in ("lw_cc", "mp_clip"):
        df = pd.read_csv(out / f"returns_{est}.csv")
        assert list(df.columns) == ["period", "optimizer", "equal_weight", "oos"]
        assert (df["oos"] == 1).all()
        assert prov["runs"][est]["scored_periods"] == len(df)
        assert prov["runs"][est]["rebalances"] == len(range(252, 3 * 252 - 1, 63))
        assert (out / f"growth_{est}.png").is_file()


def test_cash_tickers_are_left_out_for_every_leg(tmp_path):
    csv = tmp_path / "prices.csv"
    dp.SyntheticProvider(seed=7).get_prices(
        TICKERS, "2019-01-01", "2024-06-28").to_csv(csv)
    source = {"provider": "csv", "csv_path": str(csv)}
    cfg = write_cfg(tmp_path, cash_tickers=["ASSET_02", "NOT_LISTED"], **source)
    out = tmp_path / "out"
    run_backtest.main(["--config", str(cfg), "--out", str(out), "--end",
                       "2024-06-28", "--no-metrics"])
    prov = json.loads((out / "provenance.json").read_text())
    risky = [t for t in TICKERS if t != "ASSET_02"]
    assert prov["tickers_requested"] == TICKERS
    assert prov["tickers_excluded_as_cash"] == ["ASSET_02"]
    assert prov["tickers_in_panel"] == risky
    assert prov["tickers_dropped_stale"] == []
    w = pd.read_csv(out / "weights_lw_cc.csv", index_col="rebalance")
    assert list(w.columns) == risky
    assert len(w) == prov["runs"]["lw_cc"]["rebalances"]

    # Same run as a universe that never listed it, equal weight included.
    cfg = write_cfg(tmp_path, tickers=risky, **source)
    run_backtest.main(["--config", str(cfg), "--out", str(tmp_path / "b"),
                       "--end", "2024-06-28", "--no-metrics"])
    pd.testing.assert_frame_equal(
        pd.read_csv(out / "returns_lw_cc.csv"),
        pd.read_csv(tmp_path / "b" / "returns_lw_cc.csv"))


def test_snapshot_then_csv_rerun_is_identical(tmp_path):
    cfg = write_cfg(tmp_path)
    snap = tmp_path / "data" / "snapshot.csv"
    a = tmp_path / "a"
    b = tmp_path / "b"
    run_backtest.main(["--config", str(cfg), "--out", str(a), "--end",
                       "2024-06-28", "--snapshot", str(snap), "--no-metrics"])
    run_backtest.main(["--config", str(cfg), "--out", str(b), "--end",
                       "2024-06-28", "--provider", "csv", "--csv-path",
                       str(snap), "--no-metrics"])
    ra = pd.read_csv(a / "returns_lw_cc.csv")
    rb = pd.read_csv(b / "returns_lw_cc.csv")
    pd.testing.assert_frame_equal(ra, rb, check_exact=False, rtol=1e-12)
    prov_b = json.loads((b / "provenance.json").read_text())
    assert prov_b["csv_sha256"] == json.loads(
        (a / "provenance.json").read_text())["snapshot_sha256"]


def test_tickers_file_and_dropped_report(tmp_path):
    panel = dp.SyntheticProvider(seed=3).get_prices(TICKERS, "2019-01-01", "2024-06-28")
    panel.iloc[-40:, 0] = float("nan")          # ASSET_01 goes stale
    csv = tmp_path / "prices.csv"
    panel.to_csv(csv)
    tick = tmp_path / "universe.txt"
    tick.write_text("# test universe\n" + "\n".join(TICKERS) + "\n")
    cfg = write_cfg(tmp_path, provider="csv", csv_path=str(csv))
    out = tmp_path / "out"
    run_backtest.main(["--config", str(cfg), "--out", str(out), "--end",
                       "2024-06-28", "--tickers-file", str(tick), "--no-metrics"])
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["tickers_requested"] == TICKERS
    assert prov["tickers_dropped_stale"] == ["ASSET_01"]
    assert prov["tickers_missing_from_source"] == []


def test_ticker_missing_at_source_survives_snapshot_round_trip(tmp_path):
    panel = dp.SyntheticProvider(seed=4).get_prices(TICKERS, "2019-01-01", "2024-06-28")
    csv = tmp_path / "prices.csv"
    panel.drop(columns=["ASSET_03"]).to_csv(csv)      # source never had it
    cfg = write_cfg(tmp_path, provider="csv", csv_path=str(csv))
    snap = tmp_path / "snap.csv"
    a, b = tmp_path / "a", tmp_path / "b"
    run_backtest.main(["--config", str(cfg), "--out", str(a), "--end",
                       "2024-06-28", "--snapshot", str(snap), "--no-metrics"])
    run_backtest.main(["--config", str(cfg), "--out", str(b), "--end",
                       "2024-06-28", "--csv-path", str(snap), "--no-metrics"])
    for d in (a, b):
        prov = json.loads((d / "provenance.json").read_text())
        assert prov["tickers_missing_from_source"] == ["ASSET_03"]
        assert "ASSET_03" not in prov["tickers_in_panel"]
    pd.testing.assert_frame_equal(pd.read_csv(a / "returns_lw_cc.csv"),
                                  pd.read_csv(b / "returns_lw_cc.csv"))


def test_rows_after_end_do_not_change_the_universe(tmp_path):
    panel = dp.SyntheticProvider(seed=5).get_prices(TICKERS, "2019-01-01", "2024-07-31")
    end = pd.Timestamp("2024-06-27")   # a Thursday: end + 1 day is a trading day
    upto = panel.loc[:end].copy()
    # ASSET_02 stops 14 rows before --end: after ffill(limit=5) its last
    # value sits exactly on the stale cutoff, so ONE more row would drop it.
    upto.iloc[-14:, 1] = float("nan")
    longer = pd.concat([upto, panel.loc[end + pd.Timedelta(days=1):]])
    longer.loc[longer.index > end, "ASSET_02"] = float("nan")
    outs = []
    for name, frame in (("upto", upto), ("longer", longer)):
        csv = tmp_path / f"{name}.csv"
        frame.to_csv(csv)
        cfg = write_cfg(tmp_path, provider="csv", csv_path=str(csv))
        out = tmp_path / name
        run_backtest.main(["--config", str(cfg), "--out", str(out), "--end",
                           "2024-06-27", "--no-metrics"])
        outs.append(json.loads((out / "provenance.json").read_text()))
    assert outs[0]["tickers_in_panel"] == outs[1]["tickers_in_panel"]
    assert outs[0]["panel_sha256"] == outs[1]["panel_sha256"]
