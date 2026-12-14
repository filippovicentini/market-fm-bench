"""Score forecasts against realized targets.

Any parquet file in forecasts/ that follows baselines.SCHEMA is picked up, whichever
model family produced it. Each forecast is scored against the proxy it was made for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fmbench.baselines import FORECAST_DIR, proxies_for, series_for
from fmbench.targets import forward_sum

MIN_ORIGINS = 15

PERIODS = {
    "2018–2026": (None, None),
    "Unseen: Nov 2025–2026": ("2025-11-01", None),  # see significance.WINDOWS
    "Nov 2026": ("2026-11-01", "2026-11-30"),
}


def load_forecasts() -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(p) for p in sorted(FORECAST_DIR.glob("*.parquet"))], ignore_index=True
    )


def with_realized(fc: pd.DataFrame) -> pd.DataFrame:
    """Attach the realized variance (`y`) and next-day return (`r1`) to every forecast row."""
    parts = []
    for (asset, proxy), g in fc.groupby(["asset", "proxy"]):
        ret, var = series_for(asset, proxy)
        g = g.copy()
        y = pd.Series(np.nan, index=g.index)
        for h, gh in g.groupby("horizon"):
            y.loc[gh.index] = forward_sum(var, h).reindex(gh["origin"]).to_numpy()
        g["y"] = y
        g["r1"] = ret.shift(-1).reindex(g["origin"]).to_numpy()
        parts.append(g)
    return pd.concat(parts)


def primary(df: pd.DataFrame) -> pd.DataFrame:
    """Rows scored on each asset's primary proxy (gk where available, else cc)."""
    first = {a: proxies_for(a)[0] for a in df["asset"].unique()}
    return df[df["proxy"] == df["asset"].map(first)]


def qlike(y: pd.Series, f: pd.Series) -> pd.Series:
    """QLIKE loss (Patton, 2011): robust to noise in the variance proxy; 0 when f == y."""
    ratio = y / f
    return ratio - np.log(ratio) - 1


def loss_table(df: pd.DataFrame, horizon: int, start=None, end=None) -> pd.DataFrame:
    """Mean QLIKE per asset (rows) and model (columns) over origins in [start, end].

    Pass rows of a single proxy per asset (e.g. `primary(df)` or `df[df.proxy == "cc"]`).
    """
    d = df[(df["horizon"] == horizon) & (df["y"] > 0)]
    if d.groupby("asset")["proxy"].nunique().max() > 1:
        raise ValueError("loss_table needs one proxy per asset")
    if start is not None:
        d = d[d["origin"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["origin"] <= pd.Timestamp(end)]
    d = d.assign(loss=qlike(d["y"], d["var"]))
    # Common sample: an origin counts only if every model has a forecast for it, so models
    # with a calibration burn-in (fm_postprocess) are not scored on a shorter, easier window.
    wide = d.pivot_table(index=["asset", "origin"], columns="model", values="loss")
    return wide.dropna().groupby(level="asset").mean()


def var_hits(df: pd.DataFrame, level: str = "q01") -> pd.Series:
    """Share of days on which the next-day return fell below the model's quantile.

    Quantiles do not depend on the variance proxy, so only primary rows are counted.
    """
    d = primary(df)
    d = d[(d["horizon"] == 1) & d[level].notna() & d["r1"].notna()]
    return (d["r1"] < d[level]).groupby(d["model"]).mean()


def robustness(df: pd.DataFrame, horizons=(1, 5, 22)) -> pd.DataFrame:
    """Best model per asset under gk and under cc, for assets scored on both.

    A period is scored at a horizon only if it holds at least MIN_ORIGINS origins with
    observed targets (November 2026 at 22 days has 2-4, so it is skipped).
    """
    both = [a for a in df["asset"].unique() if len(proxies_for(a)) > 1]
    d = df[df["asset"].isin(both)]
    rows = []
    for period, (start, end) in PERIODS.items():
        for h in horizons:
            sel = d[(d.horizon == h) & d.y.notna() & (d.model == d.model.iloc[0])]
            if start is not None:
                sel = sel[(sel.origin >= pd.Timestamp(start)) & (sel.origin <= pd.Timestamp(end))]
            if sel.groupby(["asset", "proxy"]).size().min() < MIN_ORIGINS:
                continue
            best = {
                p: loss_table(d[d["proxy"] == p], h, start, end).idxmin(axis=1)
                for p in ("gk", "cc")
            }
            for asset in both:
                rows.append((period, h, asset, best["gk"][asset], best["cc"][asset]))
    out = pd.DataFrame(rows, columns=["period", "horizon", "asset", "best_gk", "best_cc"])
    out["agree"] = out["best_gk"] == out["best_cc"]
    return out


def main() -> None:
    df = with_realized(load_forecasts())
    r = robustness(df)
    pd.set_option("display.width", 120)
    print(r.to_string(index=False))
    print("\nAgreement on the best model:")
    print(r.groupby(["period", "horizon"])["agree"].mean().map("{:.0%}".format).to_string())


if __name__ == "__main__":
    main()
