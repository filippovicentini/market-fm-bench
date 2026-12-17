"""Export the inputs the foundation models need into gpu/inputs/, for the GPU run.

The GPU run must forecast the same series and origins as the classical models, so
both come from the same code path (baselines.series_for and MIN_HISTORY).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fmbench.baselines import MIN_HISTORY, proxies_for, series_for
from fmbench.data import UNIVERSE

EXPORT_DIR = Path(__file__).resolve().parents[2] / "gpu" / "inputs"


def main() -> None:
    series, origins = [], []
    for asset in UNIVERSE:
        for proxy in proxies_for(asset):
            ret, var = series_for(asset, proxy)
            # ret: the day's log return, a past covariate for the *_ret foundation-model runs
            series.append(
                pd.DataFrame(
                    {
                        "asset": asset,
                        "proxy": proxy,
                        "date": var.index,
                        "var": var.to_numpy(),
                        "ret": ret.to_numpy(),
                    }
                )
            )
            # every origin after the warm-up, also before ORIGIN_START: the early ones only
            # calibrate the foundation-model forecasts and are never scored
            origins.append(
                pd.DataFrame({"asset": asset, "proxy": proxy, "origin": ret.index[MIN_HISTORY:]})
            )
    series, origins = pd.concat(series), pd.concat(origins)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    series.to_parquet(EXPORT_DIR / "series.parquet", index=False)
    origins.to_parquet(EXPORT_DIR / "origins.parquet", index=False)
    n = origins.groupby(["asset", "proxy"]).size()
    print(f"{len(n)} series, {len(origins)} forecast origins -> {EXPORT_DIR}")
    print(n.to_string())


if __name__ == "__main__":
    main()
