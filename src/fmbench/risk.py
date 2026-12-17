"""Value-at-Risk backtests: are the 1-day forecasts usable as risk forecasts?

Foundation models here forecast variance, not the distribution of returns, so VaR is
built the same way for every model from its 1-day close-to-close variance forecast f
(the variance of the return the VaR must cover):

- normal:    VaR_a = z_a * sqrt(f).
- conformal: VaR_a = q_a(u) * sqrt(f), where q_a(u) is the empirical a-quantile of the
             standardized returns u_s = r_{s+1} / sqrt(f_s) over the last CONF_WINDOW
             origins whose return is already known (split conformal on the normalized
             score, i.e. filtered historical simulation). Past data only.
- native:    the classical models' own quantiles (historical simulation, normal EWMA,
             Student-t GARCH and GJR-GARCH), for reference.

So the test compares variance forecasts under one mapping, and the conformal step shows
whether a past-only correction of the tails fixes what the normal mapping gets wrong.

Every model and mapping is scored on the same origins per asset. Tests: Kupiec (1995)
unconditional coverage, Christoffersen (1998) independence and conditional coverage,
and the quantile (pinball) loss, the strictly consistent scoring rule for a quantile.
Which variance forecast gives the best VaR is decided on the conformal mapping, where
every model's VaR is built the same way: a Model Confidence Set on the pinball losses,
and a Diebold–Mariano test against GJR-GARCH.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from fmbench.evaluate import load_forecasts, with_realized
from fmbench.significance import MCS_SIZE, TABLE_DIR, WINDOWS, diebold_mariano, model_confidence_set

LEVELS = {"q01": 0.01, "q05": 0.05}
CONF_WINDOW = 500  # as the past-only calibration in fm_postprocess
CONF_MIN = 250
NATIVE = ["historical", "ewma", "garch", "gjr_garch"]
REFERENCE = "gjr_garch"  # pinball losses are reported relative to its native VaR


def var_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """1-day VaR per asset, origin, model and mapping, with the next-day return.

    Rows are kept only where every model and mapping has a VaR, so all are scored on the
    same origins (the conformal burn-in sets the start).
    """
    d = df[(df.proxy == "cc") & (df.horizon == 1) & (df["var"] > 0)].copy()
    d = d.sort_values(["asset", "model", "origin"])
    sd = np.sqrt(d["var"])
    u = d["r1"] / sd
    parts = []
    for col, a in LEVELS.items():
        z = stats.norm.ppf(a)
        # quantile of standardized returns known at the origin: u_s needs r_{s+1}, so shift 1
        qu = u.groupby([d.asset, d.model]).transform(
            lambda s, a=a: s.rolling(CONF_WINDOW, min_periods=CONF_MIN).quantile(a).shift(1)
        )
        base = d[["asset", "origin", "model", "r1"]].assign(level=col)
        parts.append(base.assign(method="normal", var_q=z * sd))
        parts.append(base.assign(method="conformal", var_q=qu * sd))
        nat = d[d.model.isin(NATIVE)]
        parts.append(
            nat[["asset", "origin", "model", "r1"]].assign(
                level=col, method="native", var_q=nat[col]
            )
        )
    v = pd.concat(parts, ignore_index=True).dropna(subset=["var_q", "r1"])
    key = v["model"] + "|" + v["method"] + "|" + v["level"]
    n_keys = key.groupby(v["asset"]).nunique()
    count = v.groupby(["asset", "origin"])["model"].transform("size")
    return v[count == v["asset"].map(n_keys)].reset_index(drop=True)


def kupiec(hits: np.ndarray, a: float) -> float:
    """p-value of the unconditional coverage test: breach rate equals a."""
    n, x = len(hits), hits.sum()
    p = x / n
    lr = -2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - p) - xlogy(x, p))
    return float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray, a: float) -> tuple[float, float]:
    """p-values of the independence test and of the conditional coverage test."""
    h0, h1 = hits[:-1], hits[1:]
    n00 = np.sum(~h0 & ~h1)
    n01 = np.sum(~h0 & h1)
    n10 = np.sum(h0 & ~h1)
    n11 = np.sum(h0 & h1)
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_ind = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    ll_one = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    lr_ind = -2 * (ll_one - ll_ind)
    x, n = hits.sum(), len(hits)
    lr_uc = -2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - x / n) - xlogy(x, x / n))
    return float(stats.chi2.sf(lr_ind, 1)), float(stats.chi2.sf(lr_uc + lr_ind, 2))


def pinball(r: pd.Series, q: pd.Series, a: float) -> pd.Series:
    """Quantile loss of forecast q for outcome r at level a."""
    return ((r < q).astype(float) - a) * (q - r)


def backtest(v: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, (start, end) in WINDOWS.items():
        w = v[v.origin >= pd.Timestamp(start)]
        if end is not None:
            w = w[w.origin <= pd.Timestamp(end)]
        for (asset, model, method, level), g in w.groupby(["asset", "model", "method", "level"]):
            g = g.sort_values("origin")
            a = LEVELS[level]
            hits = (g.r1 < g.var_q).to_numpy()
            p_ind, p_cc = christoffersen(hits, a)
            rows.append(
                {
                    "window": window,
                    "asset": asset,
                    "model": model,
                    "method": method,
                    "level": level,
                    "n": len(g),
                    "breaches": int(hits.sum()),
                    "rate": hits.mean(),
                    "kupiec_p": kupiec(hits, a),
                    "ind_p": p_ind,
                    "cc_p": p_cc,
                    "pinball": pinball(g.r1, g.var_q, a).mean(),
                }
            )
    out = pd.DataFrame(rows)
    ref = out[(out.model == REFERENCE) & (out.method == "native")].set_index(
        ["window", "asset", "level"]
    )["pinball"]
    out["pinball_ratio"] = (
        out["pinball"]
        / ref.reindex(pd.MultiIndex.from_frame(out[["window", "asset", "level"]])).to_numpy()
    )
    return out.merge(comparisons(v), how="left", on=["window", "asset", "model", "method", "level"])


def comparisons(v: pd.DataFrame) -> pd.DataFrame:
    """MCS and DM against GJR-GARCH on pinball losses, conformal mapping only."""
    c = v[v.method == "conformal"]
    c = c.assign(loss=pinball(c.r1, c.var_q, c.level.map(LEVELS)))
    rows = []
    for window, (start, end) in WINDOWS.items():
        w = c[c.origin >= pd.Timestamp(start)]
        if end is not None:
            w = w[w.origin <= pd.Timestamp(end)]
        for (asset, level), g in w.groupby(["asset", "level"]):
            losses = g.pivot_table(index="origin", columns="model", values="loss").dropna()
            pvals = model_confidence_set(losses, 1)
            for model in losses.columns:
                stat, p = (np.nan, np.nan)
                if model != REFERENCE:
                    stat, p = diebold_mariano(losses[model], losses[REFERENCE], 1)
                rows.append(
                    {
                        "window": window,
                        "asset": asset,
                        "model": model,
                        "method": "conformal",
                        "level": level,
                        "mcs_pvalue": pvals[model],
                        "in_mcs": pvals[model] > MCS_SIZE,
                        "dm_vs_gjr": stat,
                        "dm_pvalue": p,
                    }
                )
    return pd.DataFrame(rows)


def summary(out: pd.DataFrame) -> pd.DataFrame:
    """Per window, level, model and mapping, across assets."""
    g = out.groupby(["window", "level", "method", "model"])
    return pd.DataFrame(
        {
            "assets": g.size(),
            "median_rate": g.rate.median(),
            "kupiec_reject": g.kupiec_p.apply(lambda p: (p < 0.05).mean()),
            "cc_reject": g.cc_p.apply(lambda p: (p < 0.05).mean()),
            "median_pinball_ratio": g.pinball_ratio.median(),
            "in_mcs": g.in_mcs.mean(),
        }
    ).reset_index()


def main() -> None:
    df = with_realized(load_forecasts())
    v = var_forecasts(df)
    out = backtest(v)
    out.to_csv(TABLE_DIR / "var_tests.csv", index=False)
    s = summary(out)
    s.to_csv(TABLE_DIR / "var_summary.csv", index=False)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 500)
    show = [
        "historical",
        "ewma",
        "garch",
        "gjr_garch",
        "lhar",
        "chronos_3_base_ret_cal",
        "chronos_2_ret_ft_cal",
        "combo_ft_lhar",
    ]
    print(s[s.model.isin(show) & (s.window == "2018–2026")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
