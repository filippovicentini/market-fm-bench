# market-fm-bench

[![CI](https://github.com/filippovicentini/market-fm-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/filippovicentini/market-fm-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Do time-series foundation models beat 40 years of financial econometrics?**

A reproducible benchmark of time-series foundation models (Chronos-Bolt, Chronos-2,
Chronos-3, TimesFM 2.5) against classical volatility models (EWMA, GARCH, GJR-GARCH, HAR,
log-HAR with leverage) on eight markets: the S&P 500, Nasdaq, Euro Stoxx 50 and FTSE MIB,
Bitcoin, and three UCITS ETFs (MSCI World, MSCI Emerging Markets, euro government bonds).
Daily forecasts 1, 5 and 22 days ahead, 2018 to December 2026, judged with Diebold–Mariano
tests and the Model Confidence Set.

The full write-up is in [docs/writeup.md](docs/writeup.md); related work and the sources
checked are in [docs/related_work.md](docs/related_work.md).

## Findings

1. **Zero-shot, the foundation models trail the classical ones.** They beat a naive
   forecast, but GJR-GARCH and log-HAR with leverage are ahead at every horizon, by about
   20% at 22 days.
2. **Most of the gap is the leverage effect.** Volatility rises more after a fall. Given the
   daily return as a past covariate, Chronos-3 lowers its 1-day loss on equity indices by
   3–8%, and gains nothing where the effect is weak (Bitcoin, bonds, emerging markets).
3. **With the same information, a tie.** Chronos-3 + return is within 4% of log-HAR with
   leverage, which sees the same inputs, at 1 day; log-HAR is ahead at 5 and 22 days.
4. **Fine-tuning fixes calibration, not skill.** Refitting Chronos-2 + return each year
   repairs the badly calibrated series (bond ETF: loss 1.31 to 1.00 times the naive one),
   but still ties with log-HAR at 1 day and trails it by 9–27% at longer horizons. A
   tenfold learning rate overfits; LoRA does not, but gains nothing more.
5. **Combining is the most reliable choice.** The average of the fine-tuned model and
   log-HAR is in the Model Confidence Set in 85%, 100% and 92% of cases at 1, 5 and 22
   days, more than any single model, though not more accurate than the best single model
   picked after the fact.
6. **The foundation models' weak point: slow up, too high after a shock.** At 22 days from
   a turbulent origin they lose 41% to log-HAR, expecting the turbulence to last; their 1%
   VaR breaches cluster in 3–5 of 8 assets, against none for GJR-GARCH and log-HAR.
7. **Risk forecasts need a past-only tail correction, whatever the model.** A normal-quantile
   1% VaR is breached on 1.9–2.1% of days; a conformal step brings every model to 1.1–1.4%.
8. **No economic edge.** In volatility targeting the GARCH models track the target best, and
   Sharpe ratios differ by at most 0.07 against a standard error of about 0.36.
9. **No sign of memorisation.** On November 2025 onward, prices no model can have seen,
   every result keeps its sign.

| Model (2018–2026, median over 13 series) | 1 day | 5 days | 22 days |
|---|---|---|---|
| GJR-GARCH | **0.90** | 0.78 | 0.70 |
| Log-HAR with leverage | 0.91 | **0.72** | 0.68 |
| Chronos-3, zero-shot | 0.93 | 0.80 | 0.82 |
| Chronos-3 + return | 0.91 | 0.82 | 0.83 |
| Chronos-2 + return, fine-tuned | 0.91 | 0.82 | 0.81 |
| Fine-tuned + log-HAR, average | **0.90** | 0.74 | **0.67** |

*QLIKE loss relative to the naive benchmark (last month's average); lower is better.
Foundation models calibrated on past data only. All models:
[results/tables/significance.csv](results/tables/significance.csv).*

![Loss ratios by model and asset](results/figures/loss_heatmap.png)

![1% VaR from each variance forecast: coverage and clustering](results/figures/var_backtest.png)

## Research questions

1. **Volatility.** Do foundation models forecast realized volatility better than GARCH and
   HAR, which are built for it?
2. **Risk.** Does a Value-at-Risk built from their forecasts pass standard backtests? Does
   conformal prediction fix it when it does not?
3. **Economic value.** Does a better volatility forecast improve a volatility-targeted
   portfolio (tracking, Sharpe, drawdown, turnover)?

Return forecasting was planned and not pursued: the prior is that nothing beats a random
walk, and the GPU budget went to volatility.

## Design choices that make it honest

- **Out-of-sample after pretraining.** Foundation models may have seen public market data
  during pretraining. Only Chronos-3 (released December 2026) documents a training cutoff
  (2025-01-15); of the others, the last released was Chronos-2, on 20 October 2025. Every
  result is therefore also reported on November 2025 onward, a window no model can have
  seen.
- **Rolling origin, no look-ahead.** Every forecast uses only data available at its origin
  date: calibration, fine-tuning and the conformal VaR included. The tests in `tests/` change
  the future and check that nothing computed at the origin moves.
- **Robust losses.** QLIKE for volatility (Patton, 2011); pinball loss, Kupiec and
  Christoffersen tests for VaR.
- **Significance, not leaderboards.** Diebold–Mariano tests and the Model Confidence Set
  (Hansen, Lunde & Nason, 2011) decide which models are actually distinguishable. The DM test
  uses a data-dependent Newey–West bandwidth (Andrews, 1991): a fixed lag rule rejected a
  true null 24% of the time in simulation with volatility-like persistence; the adaptive one
  7–9%.
- **Enough origins.** Inference runs on long windows (2018–2026, 2023–2026). November 2026 is
  a case study told by the figures: about 20 origins at 1 and 5 days, and only 2–4 at 22
  days, since a 22-day target from a mid-November origin is not observed yet.
- **Every variant reported.** Settings tried after earlier results were known (the
  combinations, the learning-rate check, LoRA, the VaR backtests) are reported, including
  those that failed.

## Data decisions

Free daily data needs checking before it can score volatility forecasts.

- **Two variance proxies.** Garman–Klass (range-based) is efficient but reads a
  straight-line crash day as drift: on 5 Nov 2026 the Nasdaq opened at its high and closed
  5.7% lower, and Garman–Klass puts that day at 33% annualized volatility against 90% from
  the close-to-close return. Squared close-to-close returns are unbiased but noisy. Indices
  and Bitcoin are scored on both, and a result counts as robust only if it holds under both.
  UCITS ETFs, whose intraday bars are unreliable, are scored on close-to-close only. Every
  model is fitted on the proxy it is scored against.
- **Proxy scale.** Range-based variance comes out at 70–90% of close-to-close variance.
  Models fitted on returns (EWMA, GARCH) are rescaled by the ratio estimated on past data
  only, so every model forecasts the quantity it is scored on.
- **Clean starts.** Old index history often reports Open equal to the previous Close (96% of
  S&P 500 days in 2000–04), so each index starts when its bars become clean. Early ETF
  history on Borsa Italiana is stale (SWDA: unchanged close on 51% of 2011 days), and the
  trade that finally prints shows the move of several days at once; each ETF starts when
  unchanged closes fall below 5%.
- **Dropped.** EUR/USD and gold futures: their free daily bars give range-based variance far
  from close-to-close variance.
- **GARCH fits.** Fits that fail to converge or have near-infinite-variance tails (nu ≤ 2.5)
  are replaced by the last valid parameters. Fits on the IGARCH boundary (persistence = 1)
  are kept: they are genuine for Bitcoin and for euro government bonds after the 2022 rate
  shock.

## Repository layout

```
src/fmbench/
  data.py            download and cache daily OHLC prices (Yahoo Finance)
  targets.py         log returns, variance proxies, multi-horizon targets
  baselines.py       classical models                                   (CPU)
  export.py          series and forecast origins for the GPU run
  fm_postprocess.py  raw foundation-model output -> forecasts/, raw and calibrated
  combine.py         equal-weight forecast combinations
  evaluate.py        losses against the realized targets
  significance.py    Diebold–Mariano tests, Model Confidence Sets, calibrated vs raw
  risk.py            Value-at-Risk backtests, normal and conformal
  backtest.py        volatility-targeting backtest
  regimes.py         losses split by the volatility regime at the origin
  november.py        case study: the November 2026 sell-off, phase by phase
  figures.py         figures in results/figures/
gpu/
  run_fm.py          foundation-model forecasts and fine-tuning           (GPU)
  run_fm_colab.ipynb the same script on a free Colab T4
tests/               no-look-ahead and statistics tests
docs/                write-up and related work
results/             tables and figures (committed)
data/, forecasts/, gpu/inputs/, gpu/output/    generated, not committed
```

Producers and evaluator are decoupled: any model that writes the forecast schema
(`baselines.SCHEMA`) can join the benchmark.

### Forecast names

| Suffix or name | Meaning |
|---|---|
| `_raw` | foundation-model forecast as produced |
| `_cal` | the same times a scale factor learned on the previous 500 origins only |
| `_ret` | the daily return given as a past covariate |
| `_ft` | Chronos-2 fine-tuned each January on data up to 31 December, learning rate 1e-6 |
| `_ft_lr1e5`, `_ft_lora` | the same at learning rate 1e-5: all weights, or LoRA adapters |
| `lhar` | log-HAR with leverage (Corsi & Renò, 2012) |
| `combo_a_b` | equal-weight average of two forecasts, e.g. `combo_ft_lhar` |

## Reproduce

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m fmbench.data            # download prices into data/
uv run python -m fmbench.baselines       # classical forecasts into forecasts/ (~15 min on a laptop CPU)
uv run python -m fmbench.export          # series and origins into gpu/inputs/
```

**Foundation models (GPU).** `gpu/run_fm.py` installs its own dependencies
(chronos-forecasting 3.0.0, timesfm 3.0.2, peft) and pins each model checkpoint to a
Hugging Face revision. Either:

- open `gpu/run_fm_colab.ipynb` in Colab on a T4 GPU, upload `gpu/run_fm.py` and the two
  parquet files in `gpu/inputs/`, run it, and unzip its output into `gpu/output/`; or
- on a machine with an NVIDIA GPU and those packages installed, run
  `python gpu/run_fm.py --no-install --models=<names>`; outputs go to `gpu/output/`.

`--models` takes a comma-separated list (default: the four zero-shot models; add
`chronos_2_ret`, `chronos_3_base_ret`, `chronos_2_ret_ft`, `chronos_2_ret_ft_lr1e5` or
`chronos_2_ret_ft_lora` as needed). Smoke test first with `--limit=200 --ft-steps=5`;
`--dry-run` checks the data path on any machine. Fine-tuning takes 70–100 minutes per
variant on an RTX 5070 Ti.

**Scoring (CPU).**

```bash
uv run python -m fmbench.fm_postprocess  # raw and calibrated foundation-model forecasts
uv run python -m fmbench.combine         # equal-weight combinations
uv run python -m fmbench.significance    # DM tests and MCS into results/tables/
uv run python -m fmbench.risk            # VaR backtests (needed by the VaR figure)
uv run python -m fmbench.backtest        # volatility targeting
uv run python -m fmbench.regimes         # who wins in calm and turbulent markets
uv run python -m fmbench.november        # the November 2026 sell-off
uv run python -m fmbench.figures         # results/figures/
uv run pytest                            # tests
```

Prices come from Yahoo Finance through `yfinance` and are not redistributed here; a later
download can differ slightly from the one behind the committed tables.

## Citation and license

Cite with [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button). Code under
the [MIT License](LICENSE).

*Research project, not investment advice.*
