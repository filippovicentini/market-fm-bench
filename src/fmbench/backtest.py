"""Volatility targeting: does a better volatility forecast make a better portfolio?

Each evening, at the close of origin t, the position for day t+1 is set to
target / forecast volatility, capped at MAX_LEVERAGE. Forecasts are the 1-day forecasts
on the close-to-close proxy: the portfolio bears the variance of close-to-close returns.

The target is each asset's volatility over all days before its first forecast, so it is
fixed in advance and the average position stays near 1 for every asset. Returns are simple
returns of the asset, without a risk-free rate: Sharpe ratios are of total returns.

The forecast's own job is to keep realized volatility on target, so the main metric is
how far rolling 1-month realized volatility strays from it (`vol_tracking`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fmbench.baselines import FORECAST_DIR, series_for
from fmbench.data import UNIVERSE

TABLE_DIR = Path(__file__).resolve().parents[2] / "results" / "tables"

MODELS = [
    "historical",
    "ewma",
    "garch",
    "gjr_garch",
    "har",
    "lhar",
    "chronos_3_base_cal",
    "chronos_3_base_ret_cal",
    "combo_c3ret_lhar",
    "chronos_2_ret_ft_cal",
    "combo_ft_lhar",
]
MAX_LEVERAGE = 2.0
COST = 0.0005  # 5 basis points per unit of turnover
ANN = 252
WINDOWS = {"2018–2026": ("2018-01-01", None), "Unseen: Nov 2025–2026": ("2025-11-01", None)}


def positions(asset: str) -> tuple[pd.DataFrame, pd.Series, float]:
    """Position held on day t+1 (indexed by t+1) per model, next-day returns, and target."""
    ret, _ = series_for(asset, "cc")
    cols = {}
    for m in MODELS:
        f = pd.read_parquet(FORECAST_DIR / f"{m}.parquet")
        f = f[(f.asset == asset) & (f.proxy == "cc") & (f.horizon == 1)].set_index("origin")
        cols[m] = 1 / np.sqrt(f["var"])
    w = pd.DataFrame(cols).sort_index().dropna()  # origins where every model has a forecast
    target = ret.loc[ret.index < w.index[0]].std()  # daily; data before the first forecast
    w = w * target  # the columns hold 1 / forecast volatility until the target is known
    nxt = pd.Series(ret.index[1:], index=ret.index[:-1])  # origin -> the day it trades
    w = w.clip(upper=MAX_LEVERAGE)
    w = w[w.index.isin(nxt.index)]
    w.index = nxt.loc[w.index].to_numpy()
    simple = np.expm1(ret).reindex(w.index)
    return w, simple, float(target)


def stats(w: pd.Series, r: pd.Series, target: float) -> dict:
    turnover = w.diff().abs().fillna(w.iloc[0])
    pnl = w * r - COST * turnover
    wealth = (1 + pnl).cumprod()
    vol = pnl.std() * np.sqrt(ANN)
    rolling = pnl.rolling(21).std().dropna() * np.sqrt(ANN)
    return {
        "ann_return": (wealth.iloc[-1] ** (ANN / len(pnl)) - 1),
        "ann_vol": vol,
        "sharpe": pnl.mean() / pnl.std() * np.sqrt(ANN),
        "max_drawdown": (wealth / wealth.cummax() - 1).min(),
        # mean absolute gap between 1-month realized volatility and the target, in vol points
        "vol_tracking": (rolling - target * np.sqrt(ANN)).abs().mean(),
        "turnover": turnover.mean() * ANN,
        "avg_leverage": w.mean(),
    }


def run() -> pd.DataFrame:
    rows = []
    for asset in UNIVERSE:
        w, r, target = positions(asset)
        for window, (start, end) in WINDOWS.items():
            sl = slice(start, end)
            ww, rr = w.loc[sl], r.loc[sl]
            if len(ww) < 100:
                continue
            base = {
                "window": window,
                "asset": asset,
                "n": len(ww),
                "target_vol": target * np.sqrt(ANN),
            }
            bh = stats(pd.Series(1.0, index=rr.index), rr, target)
            rows.append(base | {"model": "buy_and_hold"} | bh)
            for m in MODELS:
                rows.append(base | {"model": m} | stats(ww[m], rr, target))
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    res = run()
    res.to_csv(TABLE_DIR / "vol_targeting.csv", index=False)
    pd.set_option("display.width", 200)
    for metric in ["vol_tracking", "sharpe", "max_drawdown", "turnover"]:
        print(f"\n{metric}, by asset (2018–2026):\n")
        t = res[res.window == "2018–2026"].pivot(index="asset", columns="model", values=metric)
        print(t[["buy_and_hold"] + MODELS].round(3).to_string())


if __name__ == "__main__":
    main()
