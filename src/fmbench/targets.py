"""Forecast targets: log returns and variance proxies over several horizons.

True realized variance needs intraday data, which is not free. Range-based estimators
from daily OHLC are far less noisy than squared close-to-close returns, and QLIKE/MSE
rank models consistently when evaluated against such an unbiased proxy (Patton, 2011).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 22)  # day, week, month


def clean_start(
    prices: pd.DataFrame, window: int = 250, max_bad: float = 0.02, continuous: bool = False
) -> pd.DataFrame:
    """Drop the early history where OHLC bars are unreliable.

    Free data often reports Open equal to the previous Close (or High equal to Low) for
    old index history, which makes range-based variance estimators meaningless. A series
    starts at the first date after which no trailing window has more than `max_bad`
    of such bars. For markets that trade around the clock (`continuous`), only High
    equal to Low counts as bad.
    """
    bad = prices["High"] == prices["Low"]
    if not continuous:
        bad |= prices["Open"] == prices["Close"].shift(1)
    share = bad.rolling(window, min_periods=window).mean()
    dirty = share[share > max_bad]
    return prices if dirty.empty else prices.loc[dirty.index[-1]:].iloc[1:]


def liquid_start(
    prices: pd.DataFrame, window: int = 250, max_stale: float = 0.05
) -> pd.DataFrame:
    """Drop the early history of a thinly traded ETF.

    When nobody trades, the close is carried over and the return is exactly zero; the
    move is then booked all at once on the next trade, which looks like a crash or a
    spike. A series starts after the last trailing window with more than `max_stale`
    unchanged closes.
    """
    stale = (prices["Close"].diff() == 0).astype(float)
    share = stale.rolling(window, min_periods=window).mean()
    dirty = share[share > max_stale]
    return prices if dirty.empty else prices.loc[dirty.index[-1]:].iloc[1:]


def log_returns(prices: pd.DataFrame) -> pd.Series:
    return np.log(prices["Close"]).diff().rename("ret")


def garman_klass(prices: pd.DataFrame) -> pd.Series:
    """Garman–Klass (1980) daily variance estimator, close-to-close gap included."""
    o, h, l, c = (np.log(prices[k]) for k in ("Open", "High", "Low", "Close"))
    overnight = (o - c.shift(1)) ** 2
    intraday = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return (overnight + intraday).clip(lower=0).rename("var_gk")


def forward_sum(x: pd.Series, h: int) -> pd.Series:
    """Sum of x over the next h days, aligned to the forecast origin (t+1 … t+h)."""
    return x[::-1].rolling(h).sum()[::-1].shift(-1)


def build_targets(
    prices: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
    proxy: str = "gk",
    continuous: bool = False,
) -> pd.DataFrame:
    """One row per forecast origin: future cumulative return and variance at each horizon.

    proxy="gk" uses Garman–Klass and keeps only the history with clean OHLC bars.
    proxy="cc" uses squared close-to-close returns: noisier, but it needs only closing
    prices, so it works for thinly traded ETFs whose intraday bars are unreliable.
    """
    if proxy == "gk":
        prices = clean_start(prices, continuous=continuous)
        var = garman_klass(prices)
    elif proxy == "cc":
        prices = liquid_start(prices)
        var = (log_returns(prices) ** 2).rename("var_cc")
    else:
        raise ValueError(f"unknown proxy {proxy!r}")
    ret = log_returns(prices)
    cols = {}
    for h in horizons:
        cols[f"ret_{h}"] = forward_sum(ret, h)
        cols[f"var_{h}"] = forward_sum(var, h)
    return pd.DataFrame(cols).dropna(how="all")
