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
  (Hansen, Lunde & Nason, 2011) decide which models are actually distinguishable.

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
uv run python -m fmbench.data      # download prices into data/
```

## Status

- [x] Data download and targets
- [ ] Classical baselines
- [ ] Foundation-model notebooks (Kaggle)
- [ ] Evaluation and statistical tests
- [ ] Volatility-targeting backtest
- [ ] Write-up

*Research project, not investment advice.*
