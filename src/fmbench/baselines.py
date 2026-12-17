"""Classical forecasting models, run with rolling origins and periodic refits.

Every model writes the same long-format schema (see `SCHEMA`), one row per
(asset, proxy, origin, horizon). Foundation-model notebooks write the same schema, so the
evaluator never needs to know which family a forecast came from.

No look-ahead: a forecast made at origin t uses closing data up to t only, and models
refitted at block start b use only targets that were fully observed by b.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from fmbench.data import CLOSE_ONLY, CONTINUOUS, UNIVERSE, load
from fmbench.targets import HORIZONS, clean_start, garman_klass, liquid_start, log_returns

FORECAST_DIR = Path(__file__).resolve().parents[2] / "forecasts"

ORIGIN_START = "2018-01-01"  # first forecast origin; earlier data is warm-up only
REFIT_EVERY = 63  # trading days (about a quarter) between parameter re-estimations
QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)  # one-day return quantiles, for VaR tests
SCALE_WINDOW = 1000  # days used to match return variance to the variance proxy
MIN_HISTORY = 500  # clean days required before the first forecast of an asset
# arch constrains persistence to <= 1. Fits on that boundary are IGARCH, which is a
# legitimate model (Bitcoin, euro bonds after 2022). Only fits beyond it are rejected.
MAX_PERSISTENCE = 1.0 + 1e-6

SCHEMA = ["asset", "proxy", "origin", "model", "horizon", "var"] + [
    f"q{int(q * 100):02d}" for q in QUANTILES
]


# --------------------------------------------------------------------------- inputs


def proxies_for(ticker: str) -> tuple[str, ...]:
    """Variance proxies an asset is scored on.

    "gk" (Garman–Klass) is efficient but reads a straight-line crash day as drift and
    understates it; "cc" (squared close-to-close return) is unbiased but noisy. A result
    counts as robust only if it holds under both. Thinly traded ETFs have no clean
    intraday bars, so they are scored on "cc" only.
    """
    return ("cc",) if ticker in CLOSE_ONLY else ("gk", "cc")


def series_for(ticker: str, proxy: str | None = None) -> tuple[pd.Series, pd.Series]:
    """Daily log returns and a daily variance proxy, on the same clean sample.

    `proxy` defaults to the asset's primary proxy, the first of `proxies_for`.
    """
    proxy = proxy or proxies_for(ticker)[0]
    if proxy not in proxies_for(ticker):
        raise ValueError(f"{ticker} cannot be scored on proxy {proxy!r}")
    prices = load(ticker)
    if ticker in CLOSE_ONLY:
        ret = log_returns(liquid_start(prices)).dropna()
        return ret, (ret**2).rename("proxy")
    prices = clean_start(prices, continuous=ticker in CONTINUOUS)
    both = pd.concat([log_returns(prices), garman_klass(prices)], axis=1).dropna()
    ret = both["ret"]
    var = both["var_gk"] if proxy == "gk" else ret**2
    return ret, var.rename("proxy")


def proxy_scale(ret: pd.Series, proxy: pd.Series, until: pd.Timestamp) -> float:
    """Ratio of proxy variance to squared-return variance, from data up to `until` only.

    Range-based proxies sit systematically below close-to-close variance. Models fitted
    on returns (GARCH, EWMA) are rescaled by this ratio so that every model forecasts
    the quantity it is scored against.
    """
    r = ret.loc[:until].iloc[-SCALE_WINDOW:]
    p = proxy.loc[:until].iloc[-SCALE_WINDOW:]
    return float(p.mean() / (r**2).mean())


def origins_for(index: pd.DatetimeIndex, start: str | None = ORIGIN_START) -> pd.DatetimeIndex:
    """Forecast origins: from `start`, and only after MIN_HISTORY clean days.

    start=None gives every origin after the warm-up, as the foundation-model runs get:
    the ones before ORIGIN_START only feed the past-only calibration and are not scored.
    """
    origins = index[MIN_HISTORY:]
    return origins if start is None else origins[origins >= start]


def blocks(index: pd.DatetimeIndex, start: str | None = ORIGIN_START) -> list[pd.DatetimeIndex]:
    """Forecast origins split into refit blocks."""
    origins = origins_for(index, start)
    return [origins[i : i + REFIT_EVERY] for i in range(0, len(origins), REFIT_EVERY)]


def frame(asset: str, model: str, var: pd.DataFrame, q: pd.DataFrame | None = None) -> pd.DataFrame:
    """Convert per-horizon cumulative variance (+ optional 1-day quantiles) to SCHEMA rows."""
    out = []
    for h in HORIZONS:
        df = pd.DataFrame({"origin": var.index, "horizon": h, "var": var[h].to_numpy()})
        if h == 1 and q is not None:
            for c in q.columns:
                df[c] = q[c].to_numpy()
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["asset"], df["model"] = asset, model
    return df.reindex(columns=SCHEMA)


def qcols() -> list[str]:
    return SCHEMA[6:]


# --------------------------------------------------------------------------- models


def historical(asset: str, ret: pd.Series, proxy: pd.Series) -> pd.DataFrame:
    """Naive benchmark: last month's average proxy variance, and historical-simulation quantiles."""
    daily = proxy.rolling(22).mean()
    origins = origins_for(ret.index)
    var = pd.DataFrame({h: daily.loc[origins] * h for h in HORIZONS})
    q = ret.rolling(500).quantile
    quant = pd.DataFrame({c: q(lvl).loc[origins] for c, lvl in zip(qcols(), QUANTILES)})
    return frame(asset, "historical", var, quant)


def ewma(asset: str, ret: pd.Series, proxy: pd.Series, lam: float = 0.94) -> pd.DataFrame:
    """RiskMetrics: exponentially weighted squared returns, flat term structure, normal quantiles."""
    sigma2 = (ret**2).ewm(alpha=1 - lam, adjust=False).mean()
    var_parts, q_parts = [], []
    for b in blocks(ret.index):
        k = proxy_scale(ret, proxy, b[0])
        s2 = sigma2.loc[b]
        var_parts.append(pd.DataFrame({h: k * h * s2 for h in HORIZONS}))
        z = stats.norm.ppf(QUANTILES)
        q_parts.append(pd.DataFrame(np.sqrt(s2.to_numpy())[:, None] * z, index=b, columns=qcols()))
    return frame(asset, "ewma", pd.concat(var_parts), pd.concat(q_parts))


def garch(
    asset: str,
    ret: pd.Series,
    proxy: pd.Series,
    gjr: bool = False,
    start: str | None = ORIGIN_START,
) -> pd.DataFrame:
    """GARCH(1,1) or GJR-GARCH(1,1,1) with Student-t innovations, refitted each block."""
    y = ret * 100  # arch is numerically happier in percent
    am = arch_model(y, mean="Constant", vol="GARCH", p=1, o=int(gjr), q=1, dist="t")
    hmax = max(HORIZONS)
    var_parts, q_parts = [], []
    good = None
    for b in blocks(ret.index, start):
        # last_obs is exclusive: fit on everything up to and including the block's first origin
        nxt = y.index[y.index.get_loc(b[0]) + 1] if b[0] != y.index[-1] else None
        fit = am.fit(last_obs=nxt, disp="off", show_warning=False)
        if valid_garch(fit.params, fit.convergence_flag):
            good = fit.params
        elif good is None:
            raise RuntimeError(f"{asset}: no valid GARCH fit by {b[0]:%Y-%m-%d}")
        # on a failed fit, keep the last valid parameters rather than an explosive model
        res = am.fix(good)
        fc = res.forecast(start=b[0], horizon=hmax, reindex=False)
        v = fc.variance.loc[b] / 1e4  # back to decimal returns
        k = proxy_scale(ret, proxy, b[0])
        var_parts.append(pd.DataFrame({h: k * v.iloc[:, :h].sum(axis=1) for h in HORIZONS}))
        z = am.distribution.ppf(list(QUANTILES), res.params[["nu"]].to_numpy())
        mu = res.params["mu"] / 100
        sd = np.sqrt(v.iloc[:, 0].to_numpy())
        q_parts.append(pd.DataFrame(mu + sd[:, None] * z, index=b, columns=qcols()))
    return frame(asset, "gjr_garch" if gjr else "garch", pd.concat(var_parts), pd.concat(q_parts))


def valid_garch(params: pd.Series, convergence_flag: int) -> bool:
    """Converged, positive intercept, persistence at most 1, and tails thinner than nu = 2.5.

    nu close to 2 means near-infinite variance: on stale-price data it came with
    explosive forecasts, so such fits are rejected.
    """
    persistence = params["alpha[1]"] + params["beta[1]"] + params.get("gamma[1]", 0.0) / 2
    return (
        convergence_flag == 0
        and params["omega"] > 0
        and persistence <= MAX_PERSISTENCE
        and params["nu"] > 2.5
    )


def gjr_garch_cal(asset: str, ret: pd.Series, proxy: pd.Series) -> pd.DataFrame:
    """GJR-GARCH with the foundation models' calibration in place of the fixed proxy ratio.

    A fairness check: the `_cal` foundation models are rescaled every day by a past-only,
    QLIKE-optimal factor per horizon (fm_postprocess.calibrate). Here GJR-GARCH gets the
    same factor, computed the same way from origins before ORIGIN_START on.
    """
    from fmbench.fm_postprocess import calibrate
    from fmbench.targets import forward_sum

    df = garch(asset, ret, proxy, gjr=True, start=None)
    for h, g in df.groupby("horizon"):
        df.loc[g.index, "var"] = g["var"] * calibrate(g, forward_sum(proxy, h), h)
    df = df[df["origin"] >= pd.Timestamp(ORIGIN_START)].reset_index(drop=True)
    return df.assign(model="gjr_garch_cal")


def har(asset: str, ret: pd.Series, proxy: pd.Series, leverage: bool = False) -> pd.DataFrame:
    """HAR (Corsi, 2009): future variance regressed on daily, weekly and monthly averages.

    Fitted by OLS directly on the proxy, one regression per horizon. At refit date b only
    origins whose target window ended by b are used, so no future proxy leaks in.
    leverage=True adds the daily, weekly and monthly averages of negative returns (LHAR,
    Corsi & Renò, 2012): the one model that sees both the proxy and the sign of returns.
    """
    raw = pd.DataFrame({"d": proxy, "w": proxy.rolling(5).mean(), "m": proxy.rolling(22).mean()})
    targets = {h: proxy[::-1].rolling(h).sum()[::-1].shift(-1) for h in HORIZONS}  # t+1 … t+h
    var_parts = []
    for b in blocks(ret.index):
        pos = proxy.index.get_loc(b[0])
        # Log-HAR: a level regression can predict near-zero variance, where QLIKE explodes.
        # eps keeps log() finite on days with zero proxy (unchanged closes); past data only.
        eps = 0.01 * proxy.iloc[: pos + 1].mean()
        x = np.log(raw + eps)
        if leverage:
            neg = 100 * ret.clip(upper=0)  # in percent, like the log-variance regressors' scale
            x = x.assign(nd=neg, nw=neg.rolling(5).mean(), nm=neg.rolling(22).mean())
        x.insert(0, "const", 1.0)
        preds = {}
        for h in HORIZONS:
            y = np.log(targets[h] + eps * h).rename("y")
            train = pd.concat([x, y], axis=1).iloc[: pos - h + 1].dropna()
            a, yt = train[x.columns].to_numpy(), train["y"].to_numpy()
            beta, *_ = np.linalg.lstsq(a, yt, rcond=None)
            s2 = np.var(yt - a @ beta)
            # back to levels with the lognormal mean correction, exp(mu + s2 / 2)
            preds[h] = np.exp(x.loc[b].to_numpy() @ beta + s2 / 2)
        var_parts.append(pd.DataFrame(preds, index=b))
    return frame(asset, "lhar" if leverage else "har", pd.concat(var_parts))


MODELS = {
    "historical": historical,
    "ewma": ewma,
    "garch": garch,
    "gjr_garch": lambda a, r, p: garch(a, r, p, gjr=True),
    "har": har,
    # fairness checks against the foundation models (see their docstrings)
    "gjr_garch_cal": gjr_garch_cal,
    "lhar": lambda a, r, p: har(a, r, p, leverage=True),
}


def run(models: list[str] | None = None, assets: list[str] | None = None) -> None:
    FORECAST_DIR.mkdir(exist_ok=True)
    for name in models or MODELS:
        parts = []
        for asset in assets or UNIVERSE:
            for proxy_name in proxies_for(asset):
                ret, proxy = series_for(asset, proxy_name)
                part = MODELS[name](asset, ret, proxy)
                part["proxy"] = proxy_name
                parts.append(part)
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(FORECAST_DIR / f"{name}.parquet", index=False)
        print(
            f"{name:<11} {len(df):>7} rows  {df['asset'].nunique()} assets  "
            f"proxies {sorted(df['proxy'].unique())}"
        )


if __name__ == "__main__":
    run()
