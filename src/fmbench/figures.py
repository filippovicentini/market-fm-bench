"""Static figures for the README, written to results/figures/."""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from fmbench.baselines import series_for
from fmbench.data import UNIVERSE
from fmbench.evaluate import load_forecasts, loss_table, primary, with_realized

OUT = Path(__file__).resolve().parents[2] / "results" / "figures"

# Reference palette (dataviz skill), light mode. Slots in fixed order.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOT = ["#257de0", "#f47230", "#00b894", "#8e5bd9"]
NEUTRAL = "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1b64be", "#84b9f3", "#efefef", "#f4a3a3", "#c42f30"]
)

MODEL_LABEL = {
    "historical": "Historical (1-month avg)",
    "ewma": "EWMA",
    "garch": "GARCH",
    "gjr_garch": "GJR-GARCH",
    "har": "HAR",
    "lhar": "HAR + leverage",
    # foundation models, zero-shot, after the past-only scale calibration (fm_postprocess)
    "chronos_bolt_base_cal": "Chronos-Bolt",
    "chronos_2_cal": "Chronos-2",
    "chronos_3_base_cal": "Chronos-3",
    "timesfm_2p5_cal": "TimesFM 2.5",
    # the same models with the daily return as a past-only covariate
    "chronos_2_ret_cal": "Chronos-2 + return",
    "chronos_3_base_ret_cal": "Chronos-3 + return",
    "chronos_2_ret_ft_cal": "Chronos-2 + return, fine-tuned",
}
CLASSICAL = ["ewma", "garch", "gjr_garch", "har", "lhar"]
FOUNDATION = ["chronos_bolt_base_cal", "chronos_2_cal", "chronos_3_base_cal", "timesfm_2p5_cal"]
WITH_RETURN = ["chronos_2_ret_cal", "chronos_3_base_ret_cal", "chronos_2_ret_ft_cal"]
ASSET_LABEL = {k: v.replace("iShares ", "").replace("Xtrackers ", "") for k, v in UNIVERSE.items()}
ANN = np.sqrt(252)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def november_shock(df: pd.DataFrame, asset: str = "^IXIC") -> Path:
    """Realized daily volatility vs one-day-ahead forecasts around the November 2026 shock."""
    # slow, asymmetric, and the best foundation model without and with the return
    models = ["historical", "gjr_garch", "chronos_3_base_cal", "chronos_3_base_ret_cal"]
    start, end = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-04")
    ret, proxy = series_for(asset, "gk")
    realized = np.sqrt(proxy.loc[start:end]) * ANN * 100
    abs_ret = ret.abs().loc[start:end] * ANN * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(realized.index, realized, width=0.8, color=NEUTRAL, label="Realized, Garman–Klass")
    # the close-to-close view of the same day: on straight-line crash days it sits far above
    ax.scatter(
        abs_ret.index,
        abs_ret,
        s=22,
        facecolors="white",
        edgecolors=INK2,
        linewidths=1.2,
        zorder=3,
        label="Realized, |close-to-close return|",
    )
    gk = df[(df.asset == asset) & (df.proxy == "gk") & (df.horizon == 1)]
    ends = []
    for color, m in zip(SLOT, models):
        g = gk[gk.model == m].set_index("origin")["var"]
        # a forecast made at origin t is for day t+1: plot it on the day it forecasts
        f = (np.sqrt(g) * ANN * 100).shift(1).loc[start:end]
        ax.plot(f.index, f, color=color, lw=2, label=MODEL_LABEL[m])
        ends.append([f.iloc[-1], MODEL_LABEL[m].split(" (")[0], f.index[-1]])
    # end-of-line labels, pushed apart so close lines do not print on top of each other
    ends.sort()
    for lo, hi in itertools.pairwise(ends):
        hi[0] = max(hi[0], lo[0] + 6)
    for y, text, x in ends:
        ax.annotate(
            text,
            (x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )
    # event notes sit to the left of the bar they describe, clear of the forecast lines
    for day, text, y in [
        ("2026-11-05", "5 Nov: AI sell-off", 62),
        ("2026-11-23", "20–23 Nov: whipsaw", 112),
    ]:
        ax.annotate(
            text,
            (pd.Timestamp(day), y),
            xytext=(-10, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8.5,
            color=INK2,
        )
    ax.set_ylim(0, 125)
    ax.set_ylabel("Annualized volatility (%)")
    ax.set_title(f"{ASSET_LABEL[asset]}: realized volatility vs one-day-ahead forecasts", pad=22)
    ax.text(
        0,
        1.025,
        "Oct–Dec 2026. Each line is the forecast made the evening before.",
        transform=ax.transAxes,
        color=INK2,
        fontsize=9,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, fontsize=9)
    ax.set_xlim(start - pd.Timedelta(days=1), end + pd.Timedelta(days=9))
    fig.autofmt_xdate(rotation=0, ha="center")
    path = OUT / "november_shock.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def loss_heatmap(df: pd.DataFrame, which: str = "primary") -> Path:
    """QLIKE of each model relative to the naive benchmark: below 1 beats it.

    which="primary" scores indices and Bitcoin on Garman–Klass and ETFs on close-to-close;
    which="cc" scores every asset on close-to-close, the robustness check.
    """
    df = primary(df) if which == "primary" else df[df["proxy"] == "cc"]
    note = (
        "Indices and Bitcoin scored on Garman–Klass, ETFs on close-to-close."
        if which == "primary"
        else "Robustness check: every asset scored on squared close-to-close returns."
    )
    panels = [
        ("2018–2026, 1 day ahead", loss_table(df, 1)),
        # 5 days, not 22: a 22-day target from a mid-November origin is not observed yet,
        # which would leave only 2-4 origins in the month.
        ("November 2026 shock, 5 days ahead", loss_table(df, 5, "2026-11-01", "2026-11-30")),
    ]
    models = CLASSICAL + FOUNDATION + WITH_RETURN
    assets = list(UNIVERSE)
    norm = LogNorm(vmin=1 / 8, vmax=8)
    fig, axes = plt.subplots(1, 2, figsize=(24, 4.8), sharey=True)
    for ax, (title, t) in zip(axes, panels):
        rel = t[models].div(t["historical"], axis=0).reindex(assets)
        ax.imshow(rel.to_numpy(), cmap=DIVERGING, norm=norm, aspect="auto")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(len(assets)):
            best = rel.iloc[i].idxmin()
            for j, m in enumerate(models):
                v = rel.iloc[i, j]
                dark = v < 0.25 or v > 4
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if dark else INK,
                    fontweight="bold" if m == best else "normal",
                )
        ax.set_xticks(
            range(len(models)),
            [MODEL_LABEL[m] for m in models],
            rotation=30,
            ha="right",
            rotation_mode="anchor",
        )
        ax.axvline(len(CLASSICAL) - 0.5, color=INK, lw=1.5)  # classical | foundation
        ax.axvline(len(CLASSICAL) + len(FOUNDATION) - 0.5, color=INK, lw=1.5)  # | + return
        ax.set_yticks(range(len(assets)), [ASSET_LABEL[a] for a in assets])
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(np.arange(len(models) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(assets) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
    fig.suptitle(
        "Forecast loss relative to the naive benchmark (QLIKE ratio)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.text(
        0.01,
        0.92,
        "Below 1 (blue) beats the 1-month historical average; "
        f"bold marks the best model per asset. {note} Middle: foundation models, zero-shot; "
        "right: the same models with the daily return as a covariate. All rescaled on "
        "past data only.",
        color=INK2,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = OUT / ("loss_heatmap.png" if which == "primary" else "loss_heatmap_cc.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def var_backtest() -> Path:
    """1% VaR from each model's variance forecast: coverage, and clustering of breaches.

    Reads results/tables/var_tests.csv (fmbench.risk): run that first.
    """
    models = [
        "historical",
        "ewma",
        "garch",
        "gjr_garch",
        "lhar",
        "chronos_bolt_base_cal",
        "chronos_2_cal",
        "timesfm_2p5_cal",
        "chronos_3_base_cal",
        "chronos_2_ret_cal",
        "chronos_3_base_ret_cal",
        "chronos_2_ret_ft_cal",
        "combo_ft_lhar",
    ]
    labels = {**MODEL_LABEL, "combo_ft_lhar": "Fine-tuned + HAR-lev., average"}
    v = pd.read_csv(OUT.parent / "tables" / "var_tests.csv")
    v = v[(v.window == "2018–2026") & (v.level == "q01") & v.model.isin(models)]
    rate = v.groupby(["method", "model"]).rate.median().unstack(0).reindex(models) * 100
    conf = v[v.method == "conformal"].set_index("model")
    clustered = (conf.ind_p < 0.05).groupby(level=0).sum().reindex(models)
    n_assets = conf.asset.nunique()

    y = np.arange(len(models))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 5.6), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]}
    )
    for method, color, fill, name in [
        ("normal", SLOT[0], "white", "Normal quantile"),
        ("conformal", SLOT[1], SLOT[1], "Conformal (past-only)"),
    ]:
        ax1.scatter(
            rate[method], y, s=46, color=fill, edgecolor=color, linewidth=1.6, zorder=3, label=name
        )
    ax1.hlines(y, rate.min(axis=1), rate.max(axis=1), color=GRID, lw=2, zorder=1)
    ax1.axvline(1.0, color=INK, lw=1, ls="--")
    ax1.text(1.0, -0.9, " target 1%", color=INK, fontsize=9, va="bottom")
    ax1.set_yticks(y, [labels[m] for m in models])
    ax1.set_ylim(len(models) - 0.5, -1.2)
    ax1.set_xlabel("Days with a loss beyond the 1% VaR (%, median of 8 assets)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right", frameon=False, fontsize=9)
    ax1.set_title("Coverage: conformal brings every model near target", fontsize=11, loc="left")

    ax2.barh(y, clustered, height=0.55, color=SLOT[1])
    for yi, c in zip(y, clustered):
        ax2.text(c, yi, f" {c}", va="center", fontsize=9, color=INK)
    ax2.set_xlim(0, n_assets)
    ax2.set_xlabel(f"Assets of {n_assets} with clustered breaches (conformal)")
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Clustering: conformal cannot fix it", fontsize=11, loc="left")

    fig.suptitle(
        "1-day 1% Value-at-Risk built from each variance forecast, 2019–2026",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.text(
        0.01,
        0.005,
        "Clustering: Christoffersen independence test rejected at 5%. "
        "Close-to-close returns; one common sample of origins per asset.",
        color=INK2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    path = OUT / "var_backtest.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = with_realized(load_forecasts())
    print(november_shock(df))
    print(loss_heatmap(df, "primary"))
    print(loss_heatmap(df, "cc"))
    print(var_backtest())


if __name__ == "__main__":
    main()
