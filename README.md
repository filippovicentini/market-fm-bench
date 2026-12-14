# market-fm-bench

**Do time-series foundation models beat 40 years of financial econometrics?**

A reproducible benchmark that pits zero-shot and fine-tuned time-series foundation models
(Chronos, TimesFM, Moirai, TiRex, Toto, …) against classical volatility and return models
(random walk, EWMA/RiskMetrics, GARCH, GJR-GARCH, HAR) on real market data.

## Research questions

1. **Returns.** Can foundation models forecast daily/weekly returns better than a random walk?
   (Prior: almost certainly not. Showing this rigorously is itself a result.)
2. **Volatility.** Do they forecast realized volatility better than GARCH and HAR, which are
   built specifically for it?
3. **Risk.** Are their forecast quantiles calibrated? Do they pass standard Value-at-Risk backtests?
   Does conformal prediction fix them when they are not?
4. **Economic value.** Does a better volatility forecast improve a volatility-targeted
   ETF portfolio (Sharpe, drawdown, turnover)?

## Design choices that make it honest

- **Out-of-sample after pretraining.** Foundation models may have seen public market data during
  pretraining. The test window starts after each model's documented training-data cutoff,
  and results are also reported per model on the window it cannot have seen.
- **Rolling origin, no look-ahead.** Every forecast uses only data available at its origin date.
- **Robust losses.** QLIKE and MSE for volatility (Patton, 2011), CRPS and pinball loss for
  distributions, Kupiec and Christoffersen tests for VaR.
- **Significance, not leaderboards.** Diebold–Mariano tests and the Model Confidence Set
  (Hansen, Lunde & Nason, 2011) decide which models are actually distinguishable. The DM test
  uses a data-dependent Newey–West bandwidth (Andrews, 1991): a fixed lag rule rejected a true
  null 24% of the time in simulation with volatility-like persistence; the adaptive one 7–9%.
- **Enough origins.** Inference runs on long windows (2018–2026, 2023–2026). November 2026 is
  a case study told by the figures: about 20 origins at 1 and 5 days, and only 2–4 at 22 days,
  since a 22-day target from a mid-November origin is not observed yet.

## Data decisions

Free daily data needs checking before it can score volatility forecasts.

- **Two variance proxies.** Garman–Klass (range-based) is efficient but reads a straight-line
  crash day as drift: on 5 Nov 2026 the Nasdaq opened at its high and closed 5.7% lower, and
  Garman–Klass puts that day at 33% annualized volatility against 90% from the close-to-close
  return. Squared close-to-close returns are unbiased but noisy. Indices and Bitcoin are scored
  on both, and a result counts as robust only if it holds under both. UCITS ETFs, whose
  intraday bars are unreliable, are scored on close-to-close only. Every model is fitted on the
  proxy it is scored against.
- **Proxy scale.** Range-based variance comes out at 70–90% of close-to-close variance. Models fitted
  on returns (EWMA, GARCH) are rescaled by the ratio estimated on past data only, so every model
  forecasts the quantity it is scored on.
- **Clean starts.** Old index history often reports Open equal to the previous Close (96% of
  S&P 500 days in 2000–04), so each index starts when its bars become clean. Early ETF history
  on Borsa Italiana is stale (SWDA: unchanged close on 51% of 2011 days), and the trade that
  finally prints shows the move of several days at once; each ETF starts when unchanged closes
  fall below 5%.
- **Dropped.** EUR/USD and gold futures: their free daily bars give range-based variance far
  from close-to-close variance.
- **GARCH fits.** Fits that fail to converge or have near-infinite-variance tails (nu ≤ 2.5)
  are replaced by the last valid parameters. Fits on the IGARCH boundary (persistence = 1) are
  kept: they are genuine for Bitcoin and for euro government bonds after the 2022 rate shock.

## Architecture

```
data/        downloaded prices (not committed)
src/fmbench/
  data.py      download and cache OHLC prices
  targets.py   log returns, range-based variance proxies, multi-horizon targets
  baselines.py classical models                       (runs on CPU)
  evaluate.py  losses, tests, model confidence set    (runs on CPU)
kaggle/      notebooks that run the foundation models on a free GPU and
             write forecasts in the same parquet schema as the baselines
forecasts/   one parquet file per model: date, asset, horizon, point, quantiles
results/     tables and figures
```

Producers and evaluator are decoupled: any model that writes the forecast schema can join the benchmark.

## Quickstart

```bash
uv sync
uv run python -m fmbench.data        # download prices into data/
uv run python -m fmbench.baselines   # classical forecasts into forecasts/ (~15 min on a laptop CPU)
```

## Status

- [x] Data download and targets
- [x] Classical baselines (historical, EWMA, GARCH, GJR-GARCH, log-HAR)
- [x] Foundation-model forecasts: Chronos-Bolt, Chronos-2, Chronos-3, TimesFM 2.5, zero-shot
  (Kaggle kernel or `colab/run_fm_colab.ipynb` on a free Colab T4)
- [ ] Scoring each foundation model after its training-data cutoff
- [x] Evaluation and statistical tests (QLIKE, VaR breaches, Diebold–Mariano, Model Confidence Set)
- [ ] Volatility-targeting backtest
- [ ] Write-up

*Research project, not investment advice.*
