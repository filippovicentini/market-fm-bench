"""Turn raw foundation-model forecasts from Kaggle into scored benchmark entries.

For each model two entries are written to forecasts/:

- `<model>_raw`: the zero-shot forecast as produced, no adjustment.
- `<model>_cal`: the same forecast times a scale factor learned on past data. The factor
  at origin t is the QLIKE-optimal scale, mean(y / f), over the last CAL_WINDOW origins
  whose h-day target was already observed at t. The classical models get the same kind
  of past-only scale correction (baselines.proxy_scale) or are fitted on the target.

Only origins from ORIGIN_START are written; earlier ones serve calibration only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fmbench.baselines import FORECAST_DIR, ORIGIN_START, series_for
from fmbench.targets import forward_sum

RAW_DIR = Path(__file__).resolve().parents[2] / "kaggle" / "fm_forecasts" / "output"
CAL_WINDOW = 500
CAL_MIN = 250


def calibrate(g: pd.DataFrame, realized: pd.Series, h: int) -> pd.Series:
    """Past-only QLIKE-optimal scale factor for one (asset, proxy, horizon, model) series."""
    g = g.sort_values("origin")
    y = realized.reindex(g["origin"]).to_numpy()
    ratio = pd.Series(y / g["var"].to_numpy())
    # the target of origin s is known at origin s + h: shift by h so only those are used
    k = ratio.rolling(CAL_WINDOW, min_periods=CAL_MIN).mean().shift(h)
    return pd.Series(k.to_numpy(), index=g.index)


def process(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = raw["model"].iloc[0]
    cal = raw.copy()
    cal["var"] = np.nan
    for (asset, proxy, h), g in raw.groupby(["asset", "proxy", "horizon"]):
        _, var = series_for(asset, proxy)
        k = calibrate(g, forward_sum(var, h), h)
        cal.loc[g.index, "var"] = g["var"] * k
    start = pd.Timestamp(ORIGIN_START)
    raw = raw[raw["origin"] >= start].assign(model=f"{model}_raw")
    cal = cal[cal["origin"] >= start].assign(model=f"{model}_cal")
    return raw, cal


def main(raw_dir: Path = RAW_DIR) -> None:
    FORECAST_DIR.mkdir(exist_ok=True)
    for path in sorted(raw_dir.glob("*.parquet")):
        raw, cal = process(pd.read_parquet(path))
        missing = cal["var"].isna().mean()
        for df in (raw, cal):
            name = df["model"].iloc[0]
            df.to_parquet(FORECAST_DIR / f"{name}.parquet", index=False)
        print(f"{path.stem:<20} raw + cal written; calibration missing on {missing:.1%} of rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_DIR)
