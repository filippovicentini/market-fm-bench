"""Volatility forecasts from time-series foundation models, on a Colab or local GPU.

Input  (gpu/inputs/):    series.parquet  asset, proxy, date, var, ret (variance proxy, return)
                         origins.parquet asset, proxy, origin     (same origins as baselines)
Output (gpu/output/):    <model>.parquet in the benchmark SCHEMA, one file per model,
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

The *_ft variants are fine-tuned, not zero-shot (Chronos-2 only: chronos-forecasting 3.0.0
cannot fine-tune Chronos-3). Every 1 January from FT_YEARS[0] on, a copy of the base model
is fine-tuned on all series truncated at that date, then forecasts that year's origins
only, so no forecast comes from a model that saw its target. Earlier origins are dropped.
The first year only warms up the past-only calibration (fmbench.fm_postprocess) on
out-of-sample forecasts. The library's default fine-tuning settings are used, so no
setting is chosen on test data. The one exception, *_ft_lr1e5, raises the learning rate
tenfold; it was added after the default run had been scored, as a sensitivity check, and
is reported next to it, not in its place. *_ft_lora trains low-rank adapters (LoRA, the
library's default configuration) in place of all weights, at the learning rate the
library recommends for LoRA, 1e-5; it needs `peft`.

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
# Fine-tuned each year on the data before it (see the module docstring).
MODELS["chronos_2_ret_ft"] = MODELS["chronos_2"]
MODELS["chronos_2_ft"] = MODELS["chronos_2"]
MODELS["chronos_2_ret_ft_lr1e5"] = MODELS["chronos_2"]
MODELS["chronos_2_ret_ft_lora"] = MODELS["chronos_2"]
FT_YEARS = range(2017, 2027)
FT_STEPS = 1000  # the library defaults
FT_BATCH = 256
FT_LR = 1e-6  # the library default; a name ending in _lr1e5 uses 1e-5


def is_finetuned(name: str) -> bool:
    return name.endswith("_ft") or "_ft_" in name


def ft_lr(name: str) -> float:
    return 1e-5 if name.endswith(("_lr1e5", "_lora")) else FT_LR


def ft_mode(name: str) -> str:
    return "lora" if name.endswith("_lora") else "full"


# Run by default: the zero-shot set. The *_ret variants are asked for with --models=.
DEFAULT = ["chronos_bolt_base", "chronos_2", "chronos_3_base", "timesfm_2p5"]


# --------------------------------------------------------------------------- data


def find_data() -> Path:
    if (Path.cwd() / "series.parquet").exists():  # Colab: files uploaded next to the script
        return Path.cwd()
    local = Path(__file__).resolve().parent / "inputs"  # written by fmbench.export
    if (local / "series.parquet").exists():
        return local
    raise FileNotFoundError("series.parquet not found: run fmbench.export, or upload it")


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
    pipe = BaseChronosPipeline.from_pretrained(
        repo, revision=rev, device_map="cuda", dtype=torch.float32
    )
    return predict_chronos(pipe, name, ctx, rets)


def predict_chronos(pipe, name, ctx, rets=None):
    import torch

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
            batch = [
                {"target": c, "past_covariates": {"ret": r}}
                for c, r in zip(ctx[i : i + CHUNK], rets[i : i + CHUNK])
            ]
        q, _ = pipe.predict_quantiles(batch, prediction_length=H, quantile_levels=DECILES, **kwargs)
        if isinstance(q, list):  # Chronos-2/3: one (n_variates, H, Q) tensor per series
            q = torch.stack([x[0] for x in q])
        out.append(q.float().cpu().numpy())
        progress(name, i + len(batch), len(ctx))
    return np.concatenate(out)


def run_timesfm(name, ctx):
    import timesfm

    repo, rev = MODELS[name]
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo, revision=rev, torch_compile=False)
    model.compile(
        timesfm.ForecastConfig(
            max_context=CONTEXT,
            max_horizon=128,
            per_core_batch_size=256,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            fix_quantile_crossing=True,
        )
    )
    out = []
    for i in range(0, len(ctx), CHUNK):
        _, q = model.forecast(horizon=H, inputs=list(ctx[i : i + CHUNK]))
        out.append(np.asarray(q)[:, :H, :])
        progress(name, min(i + CHUNK, len(ctx)), len(ctx))
    q = np.concatenate(out)  # (N, H, 10): index 0 is the mean head, 1..9 the deciles
    return q[..., 1:10]


def training_inputs(series: pd.DataFrame, cutoff: pd.Timestamp, with_ret: bool) -> list:
    """Every series truncated before `cutoff`, transformed as the forecast contexts are."""
    inputs = []
    for _, g in series.groupby(["asset", "proxy"], sort=False):
        g = g[pd.DatetimeIndex(g["date"]) < cutoff]
        if len(g) < CONTEXT // 2 + H:
            continue
        v = g["var"].to_numpy(dtype=np.float64)
        target = np.log(v + 0.01 * v.mean()).astype(np.float32)
        if with_ret:
            ret = (100 * g["ret"].to_numpy(dtype=np.float64)).astype(np.float32)
            inputs.append({"target": target, "past_covariates": {"ret": ret}})
        else:
            inputs.append(target)
    return inputs


def run_finetuned(name, meta, ctx, rets, series, steps, batch, out_dir):
    """One fine-tuned model per year, each forecasting only that year's origins.

    Each year's deciles are saved to out_dir/ft_parts as soon as they exist, and a rerun
    skips the years already there: a session cut short resumes where it stopped.
    """
    import shutil

    import torch
    from chronos import BaseChronosPipeline

    if ft_mode(name) == "lora":
        # without peft, chronos silently falls back to full fine-tuning at the LoRA rate
        from transformers.utils.import_utils import is_peft_available

        if not is_peft_available():
            raise RuntimeError('LoRA needs peft: pip install "peft>=0.18.1,<1"')
    repo, rev = MODELS[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"  # cpu: local smoke tests only
    base = BaseChronosPipeline.from_pretrained(
        repo, revision=rev, device_map=device, dtype=torch.float32
    )
    with_ret = "_ret" in name
    years = pd.DatetimeIndex(meta["origin"]).year.to_numpy()
    out = np.full((len(ctx), H, len(DECILES)), np.nan, dtype=np.float32)
    parts = out_dir / "ft_parts"
    parts.mkdir(exist_ok=True)
    for year in FT_YEARS:
        idx = np.flatnonzero(years == year)
        if len(idx) == 0:
            continue
        # the run settings are in the file name, so a smoke test never feeds a full run
        part = parts / f"{name}_{year}_s{steps}_b{batch}_n{len(ctx)}.npy"
        if part.exists():
            out[idx] = np.load(part)
            print(f"{name} {year}: loaded from {part.name}", flush=True)
            continue
        t0 = time.time()
        train = training_inputs(series, pd.Timestamp(f"{year}-01-01"), with_ret)
        ckpt = out_dir / "ft_tmp" / f"{name}_{year}"
        pipe = base.fit(
            train,
            prediction_length=H,
            context_length=CONTEXT,
            num_steps=steps,
            batch_size=batch,
            learning_rate=ft_lr(name),
            finetune_mode=ft_mode(name),
            output_dir=ckpt,
            remove_printer_callback=True,
        )
        fit_s = time.time() - t0
        out[idx] = predict_chronos(
            pipe,
            f"{name} {year}",
            [ctx[i] for i in idx],
            [rets[i] for i in idx] if with_ret else None,
        )
        np.save(part, out[idx])
        print(
            f"{name} {year}: {len(train)} series, fit {fit_s:.0f}s, "
            f"{len(idx)} contexts in {time.time() - t0 - fit_s:.0f}s",
            flush=True,
        )
        del pipe
        torch.cuda.empty_cache()
        shutil.rmtree(ckpt, ignore_errors=True)
    return out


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
    if Path("/content").exists() and not dry:  # Google Colab
        out_dir = Path("/content/output")
    else:  # a dry run never writes next to real outputs, which fm_postprocess reads
        out_dir = Path(__file__).resolve().parent / ("output_dryrun" if dry else "output")
    out_dir.mkdir(exist_ok=True)
    if not dry and "--no-install" not in sys.argv:  # --no-install: a prepared local machine
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "chronos-forecasting==3.0.0",
                "timesfm[torch]==3.0.2",
                "peft>=0.18.1,<1",
            ],
            check=True,
        )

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
    print(
        f"{len(ctx)} contexts from {series[['asset', 'proxy']].drop_duplicates().shape[0]} series"
    )

    # Optional: --models a,b runs only those models (e.g. to retry one that was cut short).
    chosen = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--models=")), None)
    names = chosen.split(",") if chosen else DEFAULT
    if unknown := set(names) - set(MODELS):
        raise SystemExit(f"unknown models: {sorted(unknown)}; choose from {list(MODELS)}")
    log_path = out_dir / "run_log.json"
    log = json.loads(log_path.read_text()) if chosen and log_path.exists() else {}
    # Optional: --ft-steps=N shortens fine-tuning, for a smoke test with --limit.
    steps = next(
        (int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--ft-steps=")), FT_STEPS
    )
    # Optional: --ft-batch=N shrinks the fine-tuning batch, for a smoke test on a CPU.
    batch = next(
        (int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--ft-batch=")), FT_BATCH
    )
    for name in ["naive_dryrun"] if dry else names:
        t0 = time.time()
        try:
            m, c, r, e = meta, ctx, rets, eps
            if is_finetuned(name):  # origins before the first fine-tuned year are dropped
                keep = np.flatnonzero(pd.DatetimeIndex(meta["origin"]).year >= FT_YEARS[0])
                m, e = meta.iloc[keep].reset_index(drop=True), eps[keep]
                c, r = [ctx[k] for k in keep], [rets[k] for k in keep]
                deciles = run_finetuned(name, m, c, r, series, steps, batch, out_dir)
            else:
                deciles = runner(name, r)(c)
            if deciles.shape != (len(c), H, len(DECILES)):
                raise ValueError(f"{name}: unexpected decile shape {deciles.shape}")
            var = to_cumulative_variance(deciles, e)
            if not np.isfinite(var).all() or (var <= 0).any():
                raise ValueError(f"{name}: non-finite or non-positive variance forecasts")
            to_schema(m, var, name).to_parquet(out_dir / f"{name}.parquet", index=False)
            log[name] = {
                "status": "ok",
                "seconds": round(time.time() - t0, 1),
                "rows": int(var.size),
            }
        except Exception:  # noqa: BLE001 - one failing model must not lose the others
            log[name] = {
                "status": "error",
                "seconds": round(time.time() - t0, 1),
                "error": traceback.format_exc()[-2000:],
            }
        print(name, json.dumps({k: v for k, v in log[name].items() if k != "error"}))
        if log[name]["status"] == "error":
            print(log[name]["error"])
        (out_dir / "run_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
