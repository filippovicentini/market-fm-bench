"""Score forecasts against realized targets.

Any parquet file in forecasts/ that follows baselines.SCHEMA is picked up, whichever
model family produced it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fmbench.baselines import FORECAST_DIR, series_for
from fmbench.targets import forward_sum


def load_forecasts() -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in sorted(FORECAST_DIR.glob("*.parquet"))], ignore_index=True
    )


def with_realized(fc: pd.DataFrame) -> pd.DataFrame:
    """Attach the realized variance (`y`) and next-day return (`r1`) to every forecast row."""
    parts = []
    for asset, g in fc.groupby("asset"):
        ret, proxy = series_for(asset)
        g = g.copy()
        y = pd.Series(np.nan, index=g.index)
        for h, gh in g.groupby("horizon"):
            y.loc[gh.index] = forward_sum(proxy, h).reindex(gh["origin"]).to_numpy()
        g["y"] = y
        g["r1"] = ret.shift(-1).reindex(g["origin"]).to_numpy()
        parts.append(g)
    return pd.concat(parts)


def qlike(y: pd.Series, f: pd.Series) -> pd.Series:
    """QLIKE loss (Patton, 2011): robust to noise in the variance proxy; 0 when f == y."""
    ratio = y / f
    return ratio - np.log(ratio) - 1


def loss_table(df: pd.DataFrame, horizon: int, start=None, end=None) -> pd.DataFrame:
    """Mean QLIKE per asset (rows) and model (columns) over origins in [start, end]."""
    d = df[(df["horizon"] == horizon) & (df["y"] > 0)]
    if start is not None:
        d = d[d["origin"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["origin"] <= pd.Timestamp(end)]
    d = d.assign(loss=qlike(d["y"], d["var"]))
    return d.pivot_table(index="asset", columns="model", values="loss", aggfunc="mean")


def var_hits(df: pd.DataFrame, level: str = "q01") -> pd.Series:
    """Share of days on which the next-day return fell below the model's quantile."""
    d = df[(df["horizon"] == 1) & df[level].notna() & df["r1"].notna()]
    return (d["r1"] < d[level]).groupby(d["model"]).mean()
