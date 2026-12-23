"""data_providers.py — pluggable price sources for the optimizer.

Every provider implements one method:

    get_prices(tickers, start, end) -> pd.DataFrame
        rows = trading days (DatetimeIndex), cols = tickers,
        values = split- and dividend-adjusted closing prices.

Providers
---------
SyntheticProvider   (default for the demo) — deterministic price paths
                    generated from a stated block-correlation covariance
                    with a fixed seed. Needs no key and no network; the
                    demo README is explicit that its output is synthetic.
CSVProvider         bring-your-own data: one wide CSV, first column a date,
                    one column per ticker, adjusted closes.
YFinanceProvider    Yahoo Finance via ``yfinance`` (no key required).
EODHDProvider       EODHD end-of-day API. Reads the API token from the
                    ``EODHD_API_TOKEN`` environment variable ONLY — never
                    from a file — and is disabled unless the variable is
                    set. Bring your own subscription; this repository
                    ships no vendor data.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Protocol

import numpy as np
import pandas as pd


class DataProvider(Protocol):
    def get_prices(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        ...


# ── Synthetic (demo default) ─────────────────────────────────────────────────

class SyntheticProvider:
    """Deterministic geometric-Brownian price paths from a stated covariance.

    Assets are assigned round-robin to three blocks with intra-block
    correlation 0.55 and cross-block correlation 0.15; annualized
    volatilities are spaced over [12%, 30%] and drifts over [3%, 9%].
    Paths are generated once per (tickers, seed) from a fixed epoch
    (2015-01-02), so any requested [start, end] window is a stable slice —
    the same call always returns the same numbers.
    """

    EPOCH = "2015-01-02"
    N_DAYS = 3200  # business days ≈ 12.7 years

    def __init__(self, seed: int = 7):
        self.seed = seed

    def _generate(self, tickers: list[str]) -> pd.DataFrame:
        n = len(tickers)
        blocks = [i % 3 for i in range(n)]
        corr = np.full((n, n), 0.15)
        for i in range(n):
            for j in range(n):
                if blocks[i] == blocks[j]:
                    corr[i, j] = 0.55
        np.fill_diagonal(corr, 1.0)
        vols = np.linspace(0.12, 0.30, n)
        drifts = np.linspace(0.03, 0.09, n)
        cov_daily = corr * np.outer(vols, vols) / 252.0
        chol = np.linalg.cholesky(cov_daily)
        rng = np.random.default_rng(self.seed)
        z = rng.standard_normal((self.N_DAYS, n))
        log_ret = drifts / 252.0 - 0.5 * vols ** 2 / 252.0 + z @ chol.T
        prices = 100.0 * np.exp(np.cumsum(log_ret, axis=0))
        idx = pd.bdate_range(self.EPOCH, periods=self.N_DAYS)
        return pd.DataFrame(prices, index=idx, columns=list(tickers))

    def get_prices(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        panel = self._generate(list(tickers))
        return panel.loc[pd.Timestamp(start): pd.Timestamp(end)].copy()


# ── CSV (bring your own data) ────────────────────────────────────────────────

class CSVProvider:
    """One wide CSV: first column parseable dates, one column per ticker,
    values = adjusted closes. Extra columns are ignored; missing tickers
    raise. See README for the exact format."""

    def __init__(self, path: str):
        self.path = path

    def get_prices(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        panel = pd.read_csv(self.path, index_col=0, parse_dates=True).sort_index()
        missing = [t for t in tickers if t not in panel.columns]
        if missing:
            raise ValueError(f"CSV {self.path} is missing ticker column(s): {missing}")
        panel = panel[list(tickers)]
        return panel.loc[pd.Timestamp(start): pd.Timestamp(end)].copy()


# ── Yahoo Finance (no key) ───────────────────────────────────────────────────

class YFinanceProvider:
    """Daily auto-adjusted closes via ``yfinance``. No API key; subject to
    Yahoo's own terms and availability."""

    def get_prices(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        import yfinance as yf

        raw = yf.download(tickers=list(tickers), start=start, end=end,
                          auto_adjust=True, progress=False)
        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        if not isinstance(raw.columns, pd.MultiIndex):
            closes.columns = list(tickers)
        keep = [t for t in tickers if t in closes.columns]
        if not keep:
            raise ValueError("No price data returned. Check ticker symbols.")
        return closes[keep].copy()


# ── EODHD (bring your own key) ───────────────────────────────────────────────

EODHD_BASE_URL = "https://eodhd.com/api/eod"
_EODHD_MIN_INTERVAL_S = 0.07  # stay well under the documented rate limit


def eodhd_token() -> str | None:
    return os.environ.get("EODHD_API_TOKEN") or None


def eodhd_symbol(ticker: str) -> str:
    """US-listing convention: uppercase, '.' class separators -> '-',
    '.US' suffix appended when absent (BRK.B -> BRK-B.US)."""
    t = ticker.strip().upper()
    if t.endswith(".US"):
        return t
    return t.replace(".", "-") + ".US"


def _default_fetch_json(url: str) -> list:
    req = urllib.request.Request(url, headers={
        "User-Agent": "portfolio-optimizer-public (EOD only)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


class EODHDProvider:
    """Daily ``adjusted_close`` from EODHD. The token comes from the
    ``EODHD_API_TOKEN`` environment variable only; the request URL is never
    logged (it contains the token). A ticker whose download fails is
    reported to stderr and omitted rather than aborting the batch."""

    def __init__(self, token: str | None = None, fetch_json=None):
        self.token = token or eodhd_token()
        self.fetch_json = fetch_json or _default_fetch_json
        if self.token is None:
            raise RuntimeError(
                "EODHDProvider requires the EODHD_API_TOKEN environment "
                "variable (or an explicit token argument).")

    def get_prices(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        series = {}
        last_call = 0.0
        for t in tickers:
            wait = _EODHD_MIN_INTERVAL_S - (time.monotonic() - last_call)
            if wait > 0:
                time.sleep(wait)
            last_call = time.monotonic()
            url = (f"{EODHD_BASE_URL}/{eodhd_symbol(t)}?from={start}&to={end}"
                   f"&period=d&fmt=json&api_token={self.token}")
            try:
                rows = self.fetch_json(url)
                s = pd.Series(
                    {pd.Timestamp(r["date"]): float(r["adjusted_close"])
                     for r in rows},
                    name=t).sort_index()
                if not s.empty:
                    series[t] = s
            except Exception as exc:  # noqa: BLE001 — deliberate: skip, don't log the URL
                print(f"[eodhd] {t}: download failed ({type(exc).__name__}); "
                      "omitted from the panel.", file=sys.stderr)
        if not series:
            raise ValueError("No price data returned. Check ticker symbols.")
        return pd.DataFrame(series)


# ── Shared cleaning (mirrors optimizer.fetch_prices) ─────────────────────────

def clean_prices(prices: pd.DataFrame, *, ragged: bool = True,
                 stale_tolerance_rows: int = 10,
                 ffill_limit: int = 5) -> pd.DataFrame:
    """ffill short gaps → drop stale/delisted columns (no real print in the
    last ``stale_tolerance_rows`` rows) → drop all-NaN rows (``ragged=True``)
    or any-NaN rows (``ragged=False``, rectangular)."""
    out = prices.sort_index().ffill(limit=ffill_limit)
    if len(out) > stale_tolerance_rows:
        cutoff = out.index[-stale_tolerance_rows]
        stale = [c for c in out.columns
                 if out[c].last_valid_index() is None
                 or out[c].last_valid_index() < cutoff]
        if stale:
            print(f"[data] dropping stale/delisted column(s): {stale}",
                  file=sys.stderr)
            out = out.drop(columns=stale)
    out = out.dropna(how="all") if ragged else out.dropna()
    if out.empty or out.shape[1] == 0:
        raise ValueError("Price panel is empty after cleaning.")
    return out


def split_cash(tickers: list[str], cash_tickers) -> tuple[list[str], list[str]]:
    """``(risky, cash)``: tickers split by the config's ``cash_tickers``.

    Case and a trailing ``.US`` are ignored, so ``bil`` and ``BIL.US`` match
    ``BIL``. ``cash_tickers`` may be a list, one string, or None."""
    def key(t: str) -> str:
        return t.strip().upper().removesuffix(".US")

    if isinstance(cash_tickers, str):
        cash_tickers = [cash_tickers]
    names = {key(t) for t in cash_tickers or []}
    risky = [t for t in tickers if key(t) not in names]
    return risky, [t for t in tickers if key(t) in names]


def make_provider(name: str, *, csv_path: str | None = None,
                  seed: int = 7) -> DataProvider:
    name = name.strip().lower()
    if name == "synthetic":
        return SyntheticProvider(seed=seed)
    if name == "csv":
        if not csv_path:
            raise ValueError("provider 'csv' needs csv_path in the config.")
        return CSVProvider(csv_path)
    if name == "yfinance":
        return YFinanceProvider()
    if name == "eodhd":
        return EODHDProvider()
    raise ValueError(f"unknown provider {name!r}; expected synthetic | csv | "
                     "yfinance | eodhd")
