"""Zero-shot volatility forecasts from time-series foundation models, on a Kaggle or Colab GPU.

Input  (Kaggle dataset): series.parquet  asset, proxy, date, var, ret (variance proxy, return)
                         origins.parquet asset, proxy, origin     (same origins as baselines)
Output (/kaggle/working): <model>.parquet in the benchmark SCHEMA, one file per model,
                          plus run_log.json with timings and errors.

Every model gets the same task: the log of the last CONTEXT daily variances, and the
next H steps to forecast. The *_ret variants of Chronos-2 and Chronos-3 also get the daily
returns of the same window as a past covariate: the sign of a return is what lets
GJR-GARCH raise its forecast after a fall (the leverage effect), and the zero-shot runs
never see it. Per-step deciles are turned into a mean variance by averaging
exp() over the nine deciles, then summed over 1, 5 and 22 days. A lognormal fit was
rejected: the log of a squared return has a long left tail, and the fit overstated the
mean about threefold. The decile average misses the extreme tails; that bias is stable
and is removed later by calibration on past data (fmbench.fm_postprocess).

Run locally with `--dry-run` to check the data path with a naive stand-in model:
it needs only numpy and pandas.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

CONTEXT = 512
H = 22
HORIZONS = (1, 5, 22)
QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)  # schema columns; left empty here (no VaR yet)
SCHEMA = ["asset", "proxy", "origin", "model", "horizon", "var"] + [
    f"q{int(q * 100):02d}" for q in QUANTILES
]
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHUNK = 1024

# Pinned Hugging Face revisions, so the run can be reproduced exactly.
MODELS = {
    "chronos_bolt_base": ("amazon/chronos-bolt-base", "5d9f166d69f47aef3401367a7b842e78fe97b121"),
    "chronos_2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
    "chronos_3_base": ("amazon/chronos-3-base", "82143e8cca0640097599f53020829e66423e1f20"),
    "timesfm_2p5": ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"),
}
# Same checkpoints, with the daily return as a past covariate.
MODELS["chronos_2_ret"] = MODELS["chronos_2"]
MODELS["chronos_3_base_ret"] = MODELS["chronos_3_base"]
# Run by default: the zero-shot set. The *_ret variants are asked for with --models=.
DEFAULT = ["chronos_bolt_base", "chronos_2", "chronos_3_base", "timesfm_2p5"]


# --------------------------------------------------------------------------- data


def find_data() -> Path:
    if (Path.cwd() / "series.parquet").exists():  # Colab: files uploaded next to the script
        return Path.cwd()
    for root in (Path("/kaggle/input"), Path(__file__).resolve().parents[1] / "dataset"):
        hits = sorted(root.rglob("series.parquet")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("series.parquet not found")


def build_contexts(series: pd.DataFrame, origins: pd.DataFrame):
    """Log-variance and return contexts per origin, from data up to and including the origin."""
    meta, ctx, rets, eps = [], [], [], []
    for (asset, proxy), g in series.groupby(["asset", "proxy"], sort=False):
        v = g["var"].to_numpy(dtype=np.float64)
        r = g["ret"].to_numpy(dtype=np.float64) if "ret" in g else np.full(len(g), np.nan)
        pos = pd.Series(np.arange(len(g)), index=pd.DatetimeIndex(g["date"]))
        o = origins[(origins.asset == asset) & (origins.proxy == proxy)]["origin"]
        for origin, i in zip(o, pos.loc[pd.DatetimeIndex(o)].to_numpy()):
            window = v[max(0, i - CONTEXT + 1) : i + 1]
            e = 0.01 * window.mean()  # keeps log finite on zero-variance days; past data only
            meta.append((asset, proxy, origin))
            ctx.append(np.log(window + e).astype(np.float32))
            rets.append((100 * r[max(0, i - CONTEXT + 1) : i + 1]).astype(np.float32))  # in %
            eps.append(e)
    return pd.DataFrame(meta, columns=["asset", "proxy", "origin"]), ctx, rets, np.array(eps)


def to_cumulative_variance(deciles: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Per-step log-variance deciles (N, H, 9) -> mean cumulative variance at each horizon."""
    step = np.exp(deciles).mean(axis=2) - eps[:, None]  # undo the log offset
    step = np.maximum(step, 1e-3 * eps[:, None])
    cum = np.cumsum(step, axis=1)
    return np.stack([cum[:, h - 1] for h in HORIZONS], axis=1)


# --------------------------------------------------------------------------- models
# Each runner maps a list of 1-d float32 log-variance arrays to deciles of shape (N, H, 9).


def progress(name, done, total):
    print(f"  {name}: {done}/{total} contexts", flush=True)


def run_naive(ctx):
    """Dry-run stand-in: next days' deciles are the empirical deciles of the last year."""
    d = np.stack([np.quantile(c[-250:], DECILES) for c in ctx])  # (N, 9)
    return np.repeat(d[:, None, :], H, axis=1)


def run_chronos(name, ctx, rets=None):
    import torch
    from chronos import BaseChronosPipeline

    repo, rev = MODELS[name]
    pipe = BaseChronosPipeline.from_pretrained(repo, revision=rev, device_map="cuda",
                                               dtype=torch.float32)
    kwargs = {}
    if not name.startswith("chronos_bolt"):
        # No look-ahead: a batch holds contexts of the same series at later origins, so
        # cross-learning (on by default in Chronos-3) would let a forecast see the future.
        # context_length stops the pipeline from padding every series to its maximum.
        kwargs = {"cross_learning": False, "context_length": CONTEXT}
    out = []
    for i in range(0, len(ctx), CHUNK):
        if rets is None:
            batch = [torch.from_numpy(c) for c in ctx[i : i + CHUNK]]
        else:  # the target with the return as a past-only covariate (its future is unknown)
            batch = [{"target": c, "past_covariates": {"ret": r}}
                     for c, r in zip(ctx[i : i + CHUNK], rets[i : i + CHUNK])]
        q, _ = pipe.predict_quantiles(batch, prediction_length=H, quantile_levels=DECILES,
                                      **kwargs)
        if isinstance(q, list):  # Chronos-2/3: one (n_variates, H, Q) tensor per series
            q = torch.stack([x[0] for x in q])
        out.append(q.float().cpu().numpy())
        progress(name, i + len(batch), len(ctx))
    return np.concatenate(out)


def run_timesfm(name, ctx):
    import timesfm

    repo, rev = MODELS[name]
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo, revision=rev, torch_compile=False)
    model.compile(timesfm.ForecastConfig(
        max_context=CONTEXT, max_horizon=128, per_core_batch_size=256,
        normalize_inputs=True, use_continuous_quantile_head=True, fix_quantile_crossing=True,
    ))
    out = []
    for i in range(0, len(ctx), CHUNK):
        _, q = model.forecast(horizon=H, inputs=list(ctx[i : i + CHUNK]))
        out.append(np.asarray(q)[:, :H, :])
        progress(name, min(i + CHUNK, len(ctx)), len(ctx))
    q = np.concatenate(out)  # (N, H, 10): index 0 is the mean head, 1..9 the deciles
    return q[..., 1:10]


def runner(name, rets):
    if name == "naive_dryrun":
        return lambda ctx: run_naive(ctx)
    if name.endswith("_ret"):
        if np.isnan(np.concatenate(rets)).any():
            raise ValueError("series.parquet has no usable 'ret' column: re-run fmbench.export")
        return lambda ctx: run_chronos(name, ctx, rets)
    if name.startswith("chronos"):
        return lambda ctx: run_chronos(name, ctx)
    return lambda ctx: run_timesfm(name, ctx)


# --------------------------------------------------------------------------- main


def to_schema(meta: pd.DataFrame, var: np.ndarray, model: str) -> pd.DataFrame:
    parts = []
    for j, h in enumerate(HORIZONS):
        df = meta.copy()
        df["model"], df["horizon"], df["var"] = model, h, var[:, j]
        parts.append(df)
    return pd.concat(parts, ignore_index=True).reindex(columns=SCHEMA)


def main() -> None:
    dry = "--dry-run" in sys.argv
    if Path("/kaggle/working").exists() and not dry:
        out_dir = Path("/kaggle/working")
    elif Path("/content").exists() and not dry:  # Google Colab
        out_dir = Path("/content/output")
    else:  # a dry run never writes next to real outputs, which fm_postprocess reads
        out_dir = Path(__file__).resolve().parent / ("output_dryrun" if dry else "output")
    out_dir.mkdir(exist_ok=True)
    if not dry:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "chronos-forecasting==3.0.0", "timesfm[torch]==3.0.2"], check=True)

    data = find_data()
    series = pd.read_parquet(data / "series.parquet")
    origins = pd.read_parquet(data / "origins.parquet")
    if dry:  # a fast subset: two series
        keep = series[["asset", "proxy"]].drop_duplicates().head(2)
        series = series.merge(keep)
        origins = origins.merge(keep)
    meta, ctx, rets, eps = build_contexts(series, origins)
    # Optional: --limit=N keeps N contexts spread over all series, for a quick smoke test.
    # Its output goes to a separate folder, so it can never be mistaken for a full run.
    limit = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--limit=")), None)
    if limit:
        keep = np.linspace(0, len(ctx) - 1, limit).astype(int)
        meta, eps = meta.iloc[keep].reset_index(drop=True), eps[keep]
        ctx, rets = [ctx[k] for k in keep], [rets[k] for k in keep]
        out_dir = out_dir.with_name(out_dir.name + "_smoke")
        out_dir.mkdir(exist_ok=True)
    print(f"{len(ctx)} contexts from {series[['asset', 'proxy']].drop_duplicates().shape[0]} series")

    # Optional: --models a,b runs only those models (e.g. to retry one that was cut short).
    chosen = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--models=")), None)
    names = chosen.split(",") if chosen else DEFAULT
    if unknown := set(names) - set(MODELS):
        raise SystemExit(f"unknown models: {sorted(unknown)}; choose from {list(MODELS)}")
    log_path = out_dir / "run_log.json"
    log = json.loads(log_path.read_text()) if chosen and log_path.exists() else {}
    for name in (["naive_dryrun"] if dry else names):
        t0 = time.time()
        try:
            deciles = runner(name, rets)(ctx)
            if deciles.shape != (len(ctx), H, len(DECILES)):
                raise ValueError(f"{name}: unexpected decile shape {deciles.shape}")
            var = to_cumulative_variance(deciles, eps)
            if not np.isfinite(var).all() or (var <= 0).any():
                raise ValueError(f"{name}: non-finite or non-positive variance forecasts")
            to_schema(meta, var, name).to_parquet(out_dir / f"{name}.parquet", index=False)
            log[name] = {"status": "ok", "seconds": round(time.time() - t0, 1), "rows": int(var.size)}
        except Exception:  # noqa: BLE001 - one failing model must not lose the others
            log[name] = {"status": "error", "seconds": round(time.time() - t0, 1),
                         "error": traceback.format_exc()[-2000:]}
        print(name, json.dumps({k: v for k, v in log[name].items() if k != "error"}))
        if log[name]["status"] == "error":
            print(log[name]["error"])
        (out_dir / "run_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
