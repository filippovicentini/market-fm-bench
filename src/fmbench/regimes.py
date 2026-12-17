"""Who wins when: forecast losses split by the volatility regime at the forecast origin.

A tie on average can hide a model that is better in turbulence and one that is better in
calm. The regime is read only from data known at the origin, so the split cannot favour
a model that happened to forecast high before a spike:

- level: the mean of the proxy over the last 22 days, cut into terciles per series
  (calm, normal, turbulent). The cut points use the whole 2018–2026 sample: they label
  origins, they are not an input to any forecast.
- trend: the last 5 days against the last 22 (rising if the week is above the month).

Losses within a regime are not contiguous in time, so the Diebold–Mariano counts here
are indicative; the averages are the result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fmbench.baselines import series_for
from fmbench.evaluate import load_forecasts, with_realized
from fmbench.significance import diebold_mariano, loss_matrix

TABLE_DIR = Path(__file__).resolve().parents[2] / "results" / "tables"

REFERENCE = "lhar"  # the strongest classical model
MODELS = [
    "historical",
    "gjr_garch",
    "lhar",
    "chronos_3_base_cal",
    "chronos_3_base_ret_cal",
    "chronos_2_ret_ft_cal",
    "combo_ft_lhar",
]
START = "2018-01-01"
LEVELS = ["calm", "normal", "turbulent"]


def regime_labels(asset: str, proxy: str, origins: pd.DatetimeIndex) -> pd.DataFrame:
    _, var = series_for(asset, proxy)
    month = var.rolling(22).mean()
    week = var.rolling(5).mean()
    past = pd.DataFrame({"month": month, "week": week}).reindex(origins)
    level = pd.qcut(past["month"], 3, labels=LEVELS)
    trend = np.where(past["week"] > past["month"], "rising", "falling")
    return pd.DataFrame({"level": level.astype(str), "trend": trend}, index=origins)


def run(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (asset, proxy, h), _ in df.groupby(["asset", "proxy", "horizon"]):
        losses = loss_matrix(df, asset, proxy, h, START)
        if len(losses) < 300:
            continue
        labels = regime_labels(asset, proxy, losses.index)
        for split in ["level", "trend"]:
            for regime, idx in labels.groupby(split).groups.items():
                sub = losses.loc[idx]
                ref = sub[REFERENCE]
                for model in sub.columns:
                    stat, p = (np.nan, np.nan)
                    if model != REFERENCE:
                        stat, p = diebold_mariano(sub[model], ref, h)
                    rows.append(
                        {
                            "asset": asset,
                            "proxy": proxy,
                            "horizon": h,
                            "split": split,
                            "regime": regime,
                            "model": model,
                            "n": len(sub),
                            "mean_qlike": sub[model].mean(),
                            "ratio_vs_lhar": sub[model].mean() / ref.mean(),
                            "dm_vs_lhar": stat,
                            "dm_pvalue": p,
                        }
                    )
    return pd.DataFrame(rows)


def summary(res: pd.DataFrame) -> pd.DataFrame:
    """Median loss ratio against lhar over series, and wins/losses at 5% (DM)."""
    g = res[res.model != REFERENCE].groupby(["split", "regime", "horizon", "model"])
    return pd.DataFrame(
        {
            "median_ratio": g.ratio_vs_lhar.median(),
            "share_lower": g.ratio_vs_lhar.apply(lambda r: (r < 1).mean()),
            "dm_wins": g.apply(
                lambda x: ((x.dm_pvalue < 0.05) & (x.dm_vs_lhar < 0)).sum(), include_groups=False
            ),
            "dm_losses": g.apply(
                lambda x: ((x.dm_pvalue < 0.05) & (x.dm_vs_lhar > 0)).sum(), include_groups=False
            ),
            "series": g.size(),
        }
    )


def main() -> None:
    fc = load_forecasts()
    df = with_realized(fc[fc.model.isin(MODELS)])
    res = run(df)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(TABLE_DIR / "regimes.csv", index=False)
    s = summary(res)
    pd.set_option("display.width", 200)
    for split in ["level", "trend"]:
        print(f"\nloss ratio against {REFERENCE} by {split} at the origin (2018–2026):\n")
        t = s.loc[split, "median_ratio"].unstack(["horizon"]).round(3)
        print(t.to_string())


if __name__ == "__main__":
    main()
