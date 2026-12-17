"""Statistical tests on forecast losses.

A lower average loss is not evidence of a better model: with volatility clustering,
losses are strongly autocorrelated, and h-day targets overlap. Two tests decide what
can actually be told apart:

- Diebold–Mariano (1995) with the Harvey–Leybourne–Newbold (1997) small-sample
  correction and a Newey–West variance: is model A's loss different from model B's?
- Model Confidence Set (Hansen, Lunde & Nason, 2011): the set of models that cannot be
  distinguished from the best at a given confidence level.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from fmbench.evaluate import load_forecasts, qlike, with_realized

TABLE_DIR = Path(__file__).resolve().parents[2] / "results" / "tables"

BENCHMARK = "historical"
MCS_SIZE = 0.10  # models in the set are not distinguishable from the best at 90%
MCS_REPS = 2000
SEED = 20261207

# Long windows for inference. November 2026 is a case study told by the figures:
# about 20 origins are too few for tests with autocorrelated losses.
WINDOWS = {
    "2018–2026": ("2018-01-01", None),
    "2023–2026": ("2023-01-01", None),
    # After Chronos-3's documented training cutoff (2025-01-15) and the release of every
    # other model (the last, Chronos-2, on 2025-10-20): no foundation model can have seen
    # these prices.
    "Unseen: Nov 2025–2026": ("2025-11-01", None),
}


def loss_matrix(df: pd.DataFrame, asset: str, proxy: str, horizon: int, start=None, end=None):
    """QLIKE losses, one column per model, on origins where every model has a forecast."""
    d = df[(df.asset == asset) & (df.proxy == proxy) & (df.horizon == horizon) & (df.y > 0)]
    if start is not None:
        d = d[d.origin >= pd.Timestamp(start)]
    if end is not None:
        d = d[d.origin <= pd.Timestamp(end)]
    d = d.assign(loss=qlike(d["y"], d["var"]))
    return d.pivot_table(index="origin", columns="model", values="loss").dropna()


def newey_west_var(d: np.ndarray, lags: int) -> float:
    """Long-run variance of the mean of d, Bartlett kernel."""
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v / n


def andrews_lags(d: np.ndarray) -> int:
    """Data-dependent Bartlett bandwidth, Andrews (1991) AR(1) plug-in.

    A fixed rule such as 4(n/100)^(2/9) takes about 8 lags at n = 2000, far too few for
    loss differentials as persistent as volatility: in simulation it rejected a true
    null 24% of the time at the 5% level.
    """
    n = len(d)
    x = d - d.mean()
    rho = float(np.clip((x[1:] @ x[:-1]) / (x[:-1] @ x[:-1]), -0.97, 0.97))
    alpha = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    lags = int(np.ceil(1.1447 * (alpha * n) ** (1 / 3)))
    return min(lags, n // 4)


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int) -> tuple[float, float]:
    """DM statistic and two-sided p-value. Negative statistic: model A has lower loss.

    The Newey–West lag covers both the h-1 overlap of the targets and the volatility
    clustering of the losses themselves.
    """
    d = (loss_a - loss_b).to_numpy()
    n = len(d)
    lags = max(horizon - 1, andrews_lags(d))
    var = newey_west_var(d, lags)
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var)
    h = horizon
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)  # Harvey–Leybourne–Newbold
    stat = dm * hln
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def model_confidence_set(losses: pd.DataFrame, horizon: int) -> pd.Series:
    """MCS p-value per model; models with p-value above MCS_SIZE are in the set."""
    block = max(horizon, 10)  # stationary bootstrap block keeps the loss autocorrelation
    mcs = MCS(
        losses,
        size=MCS_SIZE,
        reps=MCS_REPS,
        block_size=block,
        method="r",
        bootstrap="stationary",
        seed=SEED,
    )
    mcs.compute()
    return mcs.pvalues["Pvalue"]


def run(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (asset, proxy, h), _ in df.groupby(["asset", "proxy", "horizon"]):
        for window, (start, end) in WINDOWS.items():
            losses = loss_matrix(df, asset, proxy, h, start, end)
            if len(losses) < 100:
                continue
            pvals = model_confidence_set(losses, h)
            best = losses.mean().idxmin()
            for model in losses.columns:
                stat, p = (np.nan, np.nan)
                if model != BENCHMARK:
                    stat, p = diebold_mariano(losses[model], losses[BENCHMARK], h)
                rows.append(
                    {
                        "window": window,
                        "asset": asset,
                        "proxy": proxy,
                        "horizon": h,
                        "model": model,
                        "n": len(losses),
                        "mean_qlike": losses[model].mean(),
                        "ratio_vs_benchmark": losses[model].mean() / losses[BENCHMARK].mean(),
                        "dm_vs_benchmark": stat,
                        "dm_pvalue": p,
                        "mcs_pvalue": pvals[model],
                        "in_mcs": pvals[model] > MCS_SIZE,
                        "lowest_loss": model == best,
                    }
                )
    return pd.DataFrame(rows)


def robust_winners(res: pd.DataFrame) -> pd.DataFrame:
    """Models in the MCS under every proxy an asset is scored on."""
    in_all = res.groupby(["window", "horizon", "asset", "model"])["in_mcs"].all()
    winners = in_all[in_all].reset_index()
    return (
        winners.groupby(["window", "horizon", "asset"])["model"]
        .apply(lambda m: ", ".join(sorted(m)))
        .unstack("horizon")
    )


def calibration_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Each calibrated forecast against its own raw version: loss ratio and DM test.

    A direct comparison, unlike MCS membership, does not depend on which other models are
    in the comparison.
    """
    bases = sorted({m[:-4] for m in df["model"].unique() if m.endswith("_raw")})
    rows = []
    for (asset, proxy, h), sub in df.groupby(["asset", "proxy", "horizon"]):
        for window, (start, end) in WINDOWS.items():
            for b in bases:
                pair = sub[sub["model"].isin([b + "_cal", b + "_raw"])]
                losses = loss_matrix(pair, asset, proxy, h, start, end)
                if len(losses) < 100:
                    continue
                stat, p = diebold_mariano(losses[b + "_cal"], losses[b + "_raw"], h)
                rows.append(
                    {
                        "window": window,
                        "asset": asset,
                        "proxy": proxy,
                        "horizon": h,
                        "model": b,
                        "ratio_cal_to_raw": losses[b + "_cal"].mean() / losses[b + "_raw"].mean(),
                        "dm_cal_vs_raw": stat,
                        "dm_pvalue": p,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = with_realized(load_forecasts())
    res = run(df)
    res.to_csv(TABLE_DIR / "significance.csv", index=False)
    cal = calibration_pairs(df)
    cal.to_csv(TABLE_DIR / "calibration.csv", index=False)
    pd.set_option("display.width", 160, "display.max_colwidth", 60)
    winners = robust_winners(res)
    winners.to_csv(TABLE_DIR / "mcs_robust.csv")
    print("Models in the 90% Model Confidence Set under every proxy, by horizon:\n")
    print(winners.to_string())
    beat = res[(res.model != BENCHMARK)].assign(
        beats=lambda r: (r.dm_vs_benchmark < 0) & (r.dm_pvalue < 0.05)
    )
    print("\nShare of (asset, proxy) cases where the model beats the benchmark (DM, 5%):\n")
    print(
        beat.groupby(["window", "horizon", "model"])["beats"]
        .mean()
        .unstack("model")
        .map("{:.0%}".format)
        .to_string()
    )
    sig = cal["dm_pvalue"] < 0.05
    print(
        f"\nCalibrated vs raw, {len(cal)} comparisons: lower loss in "
        f"{(cal.ratio_cal_to_raw < 1).sum()}, significantly lower in "
        f"{(sig & (cal.dm_cal_vs_raw < 0)).sum()}, significantly higher in "
        f"{(sig & (cal.dm_cal_vs_raw > 0)).sum()}; median ratio "
        f"{cal.ratio_cal_to_raw.median():.3f}"
    )


if __name__ == "__main__":
    main()
