"""A stand-in for `yfinance` that serves the frozen December 3, 2026 data.

The Black-Litterman example fetches live market data, so two runs a day apart
see different inputs. To measure the *agent* rather than the market, the
harness binds this module as `yf` in FinTyche's sandbox. It answers the calls
the generated code makes (`download`, `Ticker(...).history/info/fast_info`,
`Tickers`) from `tests/black_litterman_replication/data/`, the same files
`BL_check.ipynb` uses, and records every call in `CALLS` so the scorer can
see which windows the agent asked for.

Prices are adjusted closes, so Open/High/Low/Close/Adj Close are all set to
that close. Anything not in the frozen data comes back empty, as real
yfinance does for an unknown ticker.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "black_litterman_replication" / "data"
_prices = pd.read_csv(DATA / "prices.csv", index_col=0, parse_dates=True)
_spy = pd.read_csv(DATA / "market_prices.csv", index_col=0, parse_dates=True)
_meta = json.loads((DATA / "yfinance_meta.json").read_text())
_irx = pd.DataFrame({"^IRX": _meta["risk_free_rate"] * 100}, index=_spy.index)
CLOSES = pd.concat([_spy, _prices, _irx], axis=1).sort_index()
AS_OF = CLOSES.index.max()  # 2026-12-03
MARKET_CAPS = _meta["market_caps"]

CALLS: list[dict] = []
__version__ = "stub-frozen-2026-12-03"


def _window(series: pd.Series, period=None, start=None, end=None) -> pd.Series:
    s = series.dropna()
    if start is not None or end is not None:
        lo = pd.Timestamp(start) if start is not None else s.index.min()
        hi = pd.Timestamp(end) if end is not None else AS_OF + pd.Timedelta(days=1)
        return s[(s.index >= lo) & (s.index < hi)]  # yfinance's end is exclusive
    period = (period or "1mo").lower()
    if period == "max":
        return s
    if period == "ytd":
        return s[s.index >= pd.Timestamp(AS_OF.year, 1, 1)]
    m = re.fullmatch(r"(\d+)(d|wk|mo|y)", period)
    if not m:
        raise ValueError(f"Invalid period '{period}'")
    n, unit = int(m.group(1)), m.group(2)
    if unit == "d":  # trading days
        return s.iloc[-n:]
    offset = {"wk": pd.DateOffset(weeks=n), "mo": pd.DateOffset(months=n), "y": pd.DateOffset(years=n)}[unit]
    return s[s.index > AS_OF - offset]


def _ohlc(close: pd.Series, auto_adjust: bool) -> pd.DataFrame:
    cols = {"Open": close, "High": close, "Low": close, "Close": close}
    if not auto_adjust:
        cols["Adj Close"] = close
    cols["Volume"] = pd.Series(0, index=close.index)
    return pd.DataFrame(cols)


def _tickers(tickers) -> list[str]:
    if isinstance(tickers, str):
        return [t for t in re.split(r"[\s,]+", tickers.strip()) if t]
    return list(tickers)


def download(tickers, period=None, start=None, end=None, interval="1d", auto_adjust=True,
             group_by="column", multi_level_index=True, progress=True, **kwargs):
    names = _tickers(tickers)
    CALLS.append({"fn": "download", "tickers": names, "period": period, "start": str(start) if start else None,
                  "end": str(end) if end else None, "interval": interval, "auto_adjust": auto_adjust})
    if interval not in ("1d", None):
        raise ValueError(f"stub only serves daily data, not interval={interval!r}")
    frames = {t: _ohlc(_window(CLOSES[t], period, start, end), auto_adjust) for t in names if t in CLOSES}
    if not frames:
        return pd.DataFrame()
    wide = pd.concat(frames, axis=1)  # columns (Ticker, Price)
    wide.columns.names = ["Ticker", "Price"]
    if group_by != "ticker":
        wide = wide.swaplevel(0, 1, axis=1)
        wide.columns.names = ["Price", "Ticker"]
        order = [c for c in ["Adj Close", "Close", "High", "Low", "Open", "Volume"] if c in wide.columns.get_level_values(0)]
        wide = wide.reindex(columns=pd.MultiIndex.from_product([order, names], names=["Price", "Ticker"]))
    wide.index.name = "Date"
    if not multi_level_index and len(names) == 1:
        wide.columns = wide.columns.droplevel("Ticker" if group_by != "ticker" else 0)
    return wide


class _FastInfo(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


class Ticker:
    def __init__(self, ticker: str, session=None):
        self.ticker = ticker

    def history(self, period="1mo", interval="1d", start=None, end=None, auto_adjust=True, **kwargs):
        CALLS.append({"fn": "Ticker.history", "tickers": [self.ticker], "period": period,
                      "start": str(start) if start else None, "end": str(end) if end else None})
        if self.ticker not in CLOSES:
            return pd.DataFrame()
        df = _ohlc(_window(CLOSES[self.ticker], period, start, end), auto_adjust=True)
        df["Dividends"] = 0.0
        df["Stock Splits"] = 0.0
        df.index = df.index.tz_localize("America/New_York")
        return df

    def _last(self):
        s = CLOSES[self.ticker].dropna() if self.ticker in CLOSES else pd.Series(dtype=float)
        return float(s.iloc[-1]) if len(s) else None

    @property
    def info(self) -> dict:
        CALLS.append({"fn": "Ticker.info", "tickers": [self.ticker]})
        last = self._last()
        cap = MARKET_CAPS.get(self.ticker)
        out = {"symbol": self.ticker, "shortName": self.ticker}
        if last is not None:
            out.update(currentPrice=last, regularMarketPrice=last, previousClose=last)
        if cap is not None:
            out.update(marketCap=cap, sharesOutstanding=cap / last if last else None)
        return out

    @property
    def fast_info(self) -> _FastInfo:
        CALLS.append({"fn": "Ticker.fast_info", "tickers": [self.ticker]})
        last = self._last()
        cap = MARKET_CAPS.get(self.ticker)
        shares = cap / last if (cap and last) else None
        return _FastInfo(market_cap=cap, marketCap=cap, last_price=last, lastPrice=last,
                         shares=shares, previous_close=last, previousClose=last)


class Tickers:
    def __init__(self, tickers, session=None):
        self.symbols = _tickers(tickers)
        self.tickers = {t: Ticker(t) for t in self.symbols}

    def history(self, period="1mo", **kwargs):
        return download(self.symbols, period=period, **kwargs)
