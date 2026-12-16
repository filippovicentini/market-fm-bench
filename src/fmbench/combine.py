"""Equal-weight forecast combinations.

Two forecasts of similar accuracy but different errors average to a better one (Bates &
Granger, 1969). Equal weights need no estimation, so a combination cannot look ahead.
The classical-only pair is the control: if it gains as much as the pairs with a
foundation model, the gain comes from combining, not from the foundation model.
"""

from __future__ import annotations

import pandas as pd

from fmbench.baselines import FORECAST_DIR

KEYS = ["asset", "proxy", "origin", "horizon"]

COMBOS = {
    "combo_c3ret_lhar": ("chronos_3_base_ret_cal", "lhar"),
    "combo_c3ret_gjr": ("chronos_3_base_ret_cal", "gjr_garch"),
    "combo_lhar_gjr": ("lhar", "gjr_garch"),  # control: classical only
    # the fine-tuned Chronos-2 + return (from 2017 only: earlier origins drop out)
    "combo_ft_lhar": ("chronos_2_ret_ft_cal", "lhar"),
    "combo_ft_gjr": ("chronos_2_ret_ft_cal", "gjr_garch"),
    "combo_ft_c3ret": ("chronos_2_ret_ft_cal", "chronos_3_base_ret_cal"),  # two foundation models
}


def combine(name: str, a: str, b: str) -> pd.DataFrame:
    fa = pd.read_parquet(FORECAST_DIR / f"{a}.parquet")[KEYS + ["var"]]
    fb = pd.read_parquet(FORECAST_DIR / f"{b}.parquet")[KEYS + ["var"]]
    both = fa.merge(fb, on=KEYS, suffixes=("_a", "_b"))
    both["var"] = (both["var_a"] + both["var_b"]) / 2  # NaN where either is missing
    return both[KEYS + ["var"]].assign(model=name)


def main() -> None:
    for name, (a, b) in COMBOS.items():
        df = combine(name, a, b)
        df.to_parquet(FORECAST_DIR / f"{name}.parquet", index=False)
        print(f"{name:<18} {a} + {b}: {len(df)} rows, {df['var'].isna().mean():.1%} missing")


if __name__ == "__main__":
    main()
