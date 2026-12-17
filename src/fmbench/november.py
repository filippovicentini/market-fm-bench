"""Case study: the November 2026 sell-off, day by day.

Two shocks and a whipsaw: an AI-led sell-off in the US on 5 November, a global one on
20 November, a rebound on 23 November. Then, for Bitcoin alone, a 15% fall on 4 December.
All of it is after every model's pretraining data.

The question is how each model's one-day forecast behaves in three phases, set by the
calendar of the events, not by the forecasts:

- before: 1 October to 4 November
- shock: 5 to 24 November
- after: 25 November to the last day with data (early December)

With 9–25 days per phase this is a description, not a test: no p-values here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fmbench.baselines import series_for
from fmbench.evaluate import load_forecasts, qlike, with_realized
from fmbench.figures import INK, INK2, MODEL_LABEL, NEUTRAL, OUT, SLOT, plt

TABLE_DIR = Path(__file__).resolve().parents[2] / "results" / "tables"

MODELS = [
    "historical",
    "gjr_garch",
    "lhar",
    "chronos_3_base_cal",
    "chronos_3_base_ret_cal",
    "chronos_2_ret_ft_cal",
    "combo_ft_lhar",
]
LABEL = MODEL_LABEL | {"combo_ft_lhar": "Fine-tuned + HAR, average"}
PHASES = {
    "before": ("2026-10-01", "2026-11-04"),
    "shock": ("2026-11-05", "2026-11-24"),
    "after": ("2026-11-25", "2026-12-31"),
}
# the evening of each fall: how far does the next day's forecast move?
CRASHES = [
    ("^IXIC", "2026-11-05"),
    ("^GSPC", "2026-11-05"),
    ("XMME.MI", "2026-11-05"),
    ("^IXIC", "2026-11-20"),
    ("^STOXX50E", "2026-11-20"),
    ("SWDA.MI", "2026-11-20"),
    ("XMME.MI", "2026-11-20"),
    ("BTC-USD", "2026-12-04"),
]


def one_day(df: pd.DataFrame) -> pd.DataFrame:
    """1-day forecasts from mid-September, with the day each one is for."""
    d = df[(df.horizon == 1) & (df.origin >= "2026-09-15") & (df.y > 0)].copy()
    parts = []
    for (asset, proxy), g in d.groupby(["asset", "proxy"]):
        _, var = series_for(asset, proxy)
        nxt = pd.Series(var.index[1:], index=var.index[:-1])
        parts.append(g.assign(target=nxt.reindex(g.origin).to_numpy()))
    return pd.concat(parts)


def phases(d: pd.DataFrame) -> pd.DataFrame:
    """Per series, phase and model: mean QLIKE, its ratio to lhar, and the level ratio.

    The level ratio is mean forecast variance over mean realized variance in the phase:
    below 1 the model forecast too little, above 1 too much.
    """
    rows = []
    for (asset, proxy), g in d.groupby(["asset", "proxy"]):
        f = g.pivot_table(index="target", columns="model", values="var").dropna()
        y = g.drop_duplicates("target").set_index("target")["y"].reindex(f.index)
        for phase, (start, end) in PHASES.items():
            k = (f.index >= start) & (f.index <= end)
            if not k.any():
                continue
            loss = f[k].apply(lambda col, yk=y[k]: qlike(yk, col).mean())
            for m in MODELS:
                rows.append(
                    {
                        "asset": asset,
                        "proxy": proxy,
                        "phase": phase,
                        "model": m,
                        "days": int(k.sum()),
                        "qlike": loss[m],
                        "ratio_vs_lhar": loss[m] / loss["lhar"],
                        "level_ratio": f.loc[k, m].mean() / y[k].mean(),
                    }
                )
    return pd.DataFrame(rows)


def reactions(d: pd.DataFrame) -> pd.DataFrame:
    """Volatility forecast made the evening of a fall over the one made the evening before."""
    rows = []
    for asset, day in CRASHES:
        for proxy, g in d[d.asset == asset].groupby("proxy"):
            f = g.pivot_table(index="origin", columns="model", values="var")
            i = f.index.get_loc(pd.Timestamp(day))
            jump = np.sqrt(f.iloc[i] / f.iloc[i - 1])
            rows.append({"asset": asset, "proxy": proxy, "day": day} | jump[MODELS].to_dict())
    return pd.DataFrame(rows)


def bias_figure(ph: pd.DataFrame) -> Path:
    """Level ratio per model and phase: each series a light dot, the median a dark one."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    order = MODELS[::-1]
    titles = {
        "before": "Before (1 Oct–4 Nov)",
        "shock": "Shock (5–24 Nov)",
        "after": "After (25 Nov–early Dec)",
    }
    for ax, phase in zip(axes, PHASES):
        p = ph[ph.phase == phase]
        for i, m in enumerate(order):
            vals = p[p.model == m]["level_ratio"]
            ax.scatter(vals, np.full(len(vals), i), s=14, color=NEUTRAL, zorder=2, lw=0)
            med = vals.median()
            ax.scatter([med], [i], s=60, color=SLOT[0], zorder=3, edgecolor="white", lw=1.5)
            ax.annotate(
                f"{med:.2f}",
                (med, i),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
        ax.axvline(1, color=INK2, lw=1, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.22, 8)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_title(titles[phase], fontsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [LABEL[m] for m in order])
    axes[1].set_xlabel("Mean forecast variance / mean realized variance (log scale)")
    fig.suptitle(
        "November 2026: every model forecast too little during the shock and too much after it",
        x=0.01,
        ha="left",
        fontsize=12,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.01,
        0.905,
        "1-day forecasts, 13 asset-proxy series. Grey: each series; blue: "
        "the median. Left of 1: too low.",
        fontsize=9,
        color=INK2,
    )
    fig.subplots_adjust(top=0.8, wspace=0.08)
    path = OUT / "november_bias.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    fc = load_forecasts()
    d = one_day(with_realized(fc[fc.model.isin(MODELS)]))
    ph, rx = phases(d), reactions(d)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ph.to_csv(TABLE_DIR / "november_phases.csv", index=False)
    rx.to_csv(TABLE_DIR / "november_reactions.csv", index=False)
    pd.set_option("display.width", 200)
    for col, what in [
        ("ratio_vs_lhar", "QLIKE against lhar"),
        ("level_ratio", "forecast / realized variance"),
    ]:
        print(f"\n{what}, median over series:\n")
        t = ph.pivot_table(index="model", columns="phase", values=col, aggfunc="median")
        print(t.loc[MODELS, list(PHASES)].round(2).to_string())
    print("\nforecast volatility the evening of a fall / the evening before:\n")
    print(rx.round(2).to_string(index=False))
    print(bias_figure(ph))


if __name__ == "__main__":
    main()
