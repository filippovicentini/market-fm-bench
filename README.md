# market-fm-bench

**Do time-series foundation models beat 40 years of financial econometrics?**

A reproducible benchmark that pits zero-shot and fine-tuned time-series foundation models
(Chronos, TimesFM, Moirai, TiRex, Toto, …) against classical volatility and return models
(random walk, EWMA/RiskMetrics, GARCH, GJR-GARCH, HAR) on real market data.

## Research questions

1. **Returns.** Can foundation models forecast daily/weekly returns better than a random walk?
   Not pursued: the prior is almost certainly not, and the GPU budget went to volatility.
2. **Volatility.** Do they forecast realized volatility better than GARCH and HAR, which are
   built specifically for it?
3. **Risk.** Does a Value-at-Risk built from their volatility forecasts pass standard
   backtests? Does conformal prediction fix it when it does not?
4. **Economic value.** Does a better volatility forecast improve a volatility-targeted
   ETF portfolio (Sharpe, drawdown, turnover)?

## Design choices that make it honest

- **Out-of-sample after pretraining.** Foundation models may have seen public market data during
  pretraining. Only Chronos-3 (released December 2026) documents a training cutoff
  (2025-01-15); of the others, the last released was Chronos-2, on 20 October 2025. Every result is therefore also reported on
  November 2025 onward, a window no model can have seen.
- **Rolling origin, no look-ahead.** Every forecast uses only data available at its origin date.
- **Robust losses.** QLIKE and MSE for volatility (Patton, 2011), pinball loss,
  Kupiec and Christoffersen tests for VaR.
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
  data.py           download and cache OHLC prices
  targets.py        log returns, range-based variance proxies, multi-horizon targets
  baselines.py      classical models                               (CPU)
  export.py         series and forecast origins for the GPU run
  fm_postprocess.py raw foundation-model output -> forecasts/, raw and calibrated
  evaluate.py       losses against the realized targets            (CPU)
  combine.py        equal-weight forecast combinations
  backtest.py       volatility-targeting backtest
  regimes.py        losses split by the volatility regime at the origin
  november.py       case study: the November 2026 sell-off, phase by phase
  risk.py           Value-at-Risk backtests, normal and conformal
  significance.py   Diebold–Mariano tests and Model Confidence Sets
  figures.py        figures in results/figures/
colab/       notebook that runs the foundation models on a free Colab T4 GPU
kaggle/      run_fm.py (the GPU script) and its inputs and outputs; the folder name is
             historical, the same script runs on Colab
forecasts/   one parquet file per model, in one shared schema (not committed)
results/     tables and figures
```

Producers and evaluator are decoupled: any model that writes the forecast schema can join the benchmark.

Each foundation model enters twice: `_raw`, the zero-shot forecast as produced, and `_cal`,
the same forecast times a scale factor learned on past origins only, as the classical
models get.

## Quickstart

```bash
uv sync
uv run python -m fmbench.data            # download prices into data/
uv run python -m fmbench.baselines       # classical forecasts into forecasts/ (~15 min on a laptop CPU)
uv run python -m fmbench.export          # series and origins into kaggle/dataset/
```

Then open `colab/run_fm_colab.ipynb` in Colab on a T4 GPU, upload `kaggle/fm_forecasts/run_fm.py`
and the two parquet files in `kaggle/dataset/`, and run it. Unzip its output into
`kaggle/fm_forecasts/output/`, then:

```bash
uv run python -m fmbench.fm_postprocess  # raw and calibrated foundation-model forecasts
uv run python -m fmbench.combine         # equal-weight combinations
uv run python -m fmbench.evaluate        # losses
uv run python -m fmbench.significance    # DM tests and MCS into results/tables/
uv run python -m fmbench.risk            # VaR backtests (needed by the VaR figure)
uv run python -m fmbench.figures         # results/figures/
uv run python -m fmbench.backtest        # volatility targeting into results/tables/
uv run python -m fmbench.regimes         # who wins in calm and turbulent markets
uv run python -m fmbench.november        # the November 2026 sell-off
```

## Results so far

Volatility, scored with QLIKE; "best" means the Model Confidence Set at 10%, on both proxies
(`results/tables/mcs_robust.csv`). Which models make the set depends on which models are in
the comparison: the shares below are with all 31 forecasts compared, and they move by a
few points each time a model is added.

- **Equity indices, 1 day, zero-shot: GJR-GARCH.** Among the classical and zero-shot models
  it is often the only one in the set on the S&P 500, Nasdaq, Euro Stoxx 50, FTSE MIB and
  SWDA over 2018–2026. It is the one model that knows the sign of each return, and
  volatility rises more after a fall than after a rise.
- **Give the foundation model the return, and it catches up.** Chronos-3 with the daily return
  as a past-only covariate (`chronos_3_base_ret_cal`) lowers its 1-day QLIKE on the equity
  indices by 3–4% on the close-to-close proxy and 6–8% on Garman–Klass over 2018–2026.
  Where the leverage effect is weak or absent (Bitcoin, the bond and emerging-market ETFs)
  the covariate does not help, as the hypothesis predicts. Chronos-2 gains less.
- **With the same information, a tie, not a win.** Against GJR-GARCH, Chronos-3 + return ties
  on close-to-close and wins on Garman–Klass (loss ratio 0.83–0.92), but GJR-GARCH sees
  returns only, not the daily range. A fairness check gives the classical side the same
  inputs and the same calibration:
  - `lhar`, log-HAR with leverage (Corsi & Renò, 2012), fitted on the proxy and the sign of
    past returns, like Chronos-3 + return. At 1 day the two are within 4% of each other
    on every index and proxy over 2018–2026 (within 6% over 2023–2026). Which of the two
    makes the Model Confidence Set changes with the other models in the comparison, a sign
    that neither is clearly better. At 5 and 22 days `lhar` and GJR-GARCH are ahead.
  - `gjr_garch_cal`, GJR-GARCH rescaled by the foundation models' own past-only calibration
    in place of its fixed return-to-proxy ratio. It changes the 1-day loss by under 1% on
    most series: calibration was not what separated the models.
- **Combining helps reliability, not accuracy, and only at 1 day.** The equal-weight
  average of Chronos-3 + return and `lhar` (`combo_c3ret_lhar`) matches, at 1 day, the
  best of its single models in each series (median loss ratio 0.997 over 2018–2026),
  without knowing in advance which one that is. At 1 day it is in the Model Confidence Set
  in 77% of asset-proxy cases over 2018–2026 (85% over 2023–2026), against 77% (62%) for
  Chronos-3 + return, 62% (54%) for GJR-GARCH and 38% (54%) for `lhar`. The classical-only
  control (`lhar` + GJR-GARCH) is in it in 54% (54%) and loses 1–2% to the best single
  model: the foundation model adds errors the classical
  models do not share. At 5 and 22 days the pairs with Chronos-3 lose to `lhar` alone.
- **Fine-tuning fixes the weak assets, but does not beat the classical models.** Chronos-2
  + return, fine-tuned once a year on the 13 series up to 31 December and used for the
  next year only (`chronos_2_ret_ft_cal`; 1000 steps, the library's default learning rate
  1e-6, about 7 minutes a year on one RTX 5070 Ti), beats its own zero-shot version on
  every asset and proxy at 1 day over 2018–2026. The 1-day gain is 1–4% on the indices
  and Bitcoin, and 14–31% on the series where the zero-shot model was miscalibrated: the
  bond ETF (loss ratio 1.31 to 1.00 against the naive benchmark), emerging markets (1.41
  to 0.97) and MSCI World. At 5 and 22 days the gain is 3–8%. Against the other models
  it is a tie at 1 day: within 4% of `lhar` on 12 of 13 series, and 4–7% behind Chronos-3 +
  return on the indices on Garman–Klass. At 5 and 22 days `lhar` stays ahead by 9–27%. On the unseen
  window it keeps its gain over zero-shot Chronos-2 (median ratio 0.97–0.99 at 1 day).
  Its share of 1-day cases in the Model Confidence Set is 46% over 2018–2026 and 77% over
  2023–2026.
- **A tenfold learning rate overfits.** The same run with learning rate 1e-5
  (`chronos_2_ret_ft_lr1e5_cal`, a sensitivity check chosen after the run above was
  scored) drives the training loss much lower (from about 3.0 to 2.2–2.6 in each year's
  fit), and the forecasts get worse. Against the 1e-6 run its median 1-day
  loss is 14–17% higher over 2018–2022, 6–9% higher over 2023 to October 2025 and 4–11%
  higher on the unseen window, and 16–45% higher at 22 days. It is also behind
  zero-shot Chronos-2 + return almost everywhere. The damage is worst in the early years, when each fit
  sees the least data, and the final training loss rises year by year as the data grow:
  with 11–13 series the model memorizes its training windows. A gentle fine-tune is the
  useful one here.
- **LoRA: no overfitting, and no gain.** Training only low-rank adapters
  (`chronos_2_ret_ft_lora_cal`; the library's default LoRA configuration at its
  recommended learning rate 1e-5, same yearly schedule, about 10 minutes a year) does not
  overfit at the rate where full fine-tuning does: it is 10–23% better than the 1e-5 full
  run over 2018–2026 and beats zero-shot Chronos-2 + return on all 13 cases at 1 day.
  Against the 1e-6 full run it is a tie: median loss ratio 0.99–1.00 at every horizon
  over 2018–2026, slightly behind over 2023–2026 (1.01 at 1 day, worse in all 13 cases;
  1.03–1.06 at 5 and 22 days), and it repairs the bond ETF less (1.07 against the naive
  benchmark, against 1.00). Against `lhar`: within 4% on 11 of 13 cases at 1 day, 7–18%
  behind at 5 and 22 days. Two fine-tuning recipes reach the same accuracy, so more
  fine-tuning experiments on these 13 series are not pursued.
- **Fine-tuned plus `lhar`: the most reliable forecast at every horizon, but not more
  accurate than the best single model.** The equal-weight average of the fine-tuned
  Chronos-2 + return and `lhar` (`combo_ft_lhar`) beats both of its parts at 1 day (median
  loss 2% below the fine-tuned model and 1.4% below `lhar` over 2018–2026, lower than
  `lhar` in 85% of cases), and beats the fine-tuned model at 5 and 22 days in every case.
  It is in the Model Confidence Set in 85% of cases at 1 day, 100% at 5 days and 92% at 22
  days, in both 2018–2026 and 2023–2026, the only model at 85% or more at every horizon
  in both windows. Unlike the Chronos-3 pair, it does not lose to `lhar` at 5 days
  (ratio 1.00); at 22 days `lhar` alone is still 2–5% better. Against the best single model
  in each series, picked after the fact, it is within 1% at 1 and 5 days (2018–2026 and
  2023–2026; up to 3% behind on the unseen window): no accuracy
  gain over the old Chronos-3 + return pair either (ratio 1.004 at 1 day). Two foundation
  models together (`combo_ft_c3ret`) are worse at 5 and 22 days (4–27% behind the best
  single model): their errors are too alike to cancel.
- **No regime where the foundation models win; at long horizons they lose in turbulence.**
  Origins are split by what is known on the day: the last month's volatility in terciles
  (calm, normal, turbulent) and whether the last week is above it (rising) or below
  (falling) (`results/tables/regimes.csv`, 2018–2026, against `lhar`). At 1 day Chronos-3 +
  return, the fine-tuned Chronos-2 + return and GJR-GARCH are within 4% of `lhar` in every
  regime. Chronos-3 + return and the fine-tuned
  Chronos-2 + return do slightly better when volatility is falling (median ratio 0.99) and
  slightly worse when it is rising (1.02–1.03, lower than `lhar` in 1 of 13 series for the
  fine-tuned model): they follow a rise a little late. At 22 days from a turbulent origin
  both lose 41% and fail the Diebold–Mariano test against `lhar` in 5–6 of 13 series.
  They forecast too high, as if the turbulence would last (median log ratio of forecast to
  realized 0.51–0.57, against 0.31 for `lhar`), where log-HAR expects the mean reversion
  that follows. The combination with `lhar` is the steadiest: lower than `lhar` alone at
  1 day in every regime (0.98–1.00) and never more than 4% behind it except at 22 days
  from turbulence (12%).
- **November 2026: too low during the shock, too high after, for every model.** Over the
  US sell-off of 5 November, the global fall of 20 November and the rebound of 23 November,
  every model's median 1-day forecast variance (naive excepted) was 16–30% below the
  realized one, then 24–44% above it once volatility fell back (`november.py`,
  `results/figures/november_bias.png`; 9–25 days per phase, descriptive only). Zero-shot
  Chronos-3 barely reacted the evening of a crash (+15% on the Nasdaq, Garman–Klass, 5
  November, against +73% for GJR-GARCH) and lost 31% to `lhar` during the shock; with the
  return it reacted as strongly as the classical models (+97%) and the gap fell to 9%.
  After the shock Chronos-3 + return was the closest to the realized level and the
  fine-tuned model overshot about as much as GJR-GARCH. The combination with `lhar` stayed within 1% of
  `lhar` in every phase. On Bitcoin's 15% fall of 4 December the fine-tuned model lowered
  its Garman–Klass forecast by 22% while every other model raised it.
- **Value-at-Risk: a conformal step fixes coverage, not clustering.** Every model's 1-day
  close-to-close variance forecast is turned into a 1% and 5% VaR, with a normal quantile
  or with a past-only conformal quantile of standardized returns (`risk.py`,
  `results/tables/var_tests.csv`, `results/figures/var_backtest.png`; common sample from
  early 2019). With the normal quantile almost every model breaches the 1% VaR too often
  (median 1.9–2.1% of days; Kupiec rejects in 6–8 of 8 assets), `lhar` less (1.3%) because
  its level runs higher, which makes it too cautious at 5% (3.9%). GJR-GARCH with its own
  Student-t quantiles breaches on 1.6% of days. The conformal step brings every model to
  1.1–1.4% and 5.0–5.1%. But the zero-shot foundation models' 1% breaches cluster
  (Christoffersen independence rejected in 3–5 of 8 assets, against 0 for GJR-GARCH and
  `lhar`): they react late to a rise in volatility. The return covariate and fine-tuning
  reduce this to 2–4 of 8, `combo_ft_lhar` to 1. By pinball loss `lhar` and `combo_ft_lhar`
  lead (0.98–0.99 of native GJR-GARCH at 1%), the fine-tuned and return-aware foundation
  models are 2–5% behind, the zero-shot ones 6–12%; at 5% the zero-shot ones are
  significantly worse than GJR-GARCH in 6 of 8 assets. The unseen window has 0–10 breaches
  per asset at 1% (median 3), too few to test.
- **No economic edge in volatility targeting.** Each evening the position is set to target
  / forecast volatility (cap 2x, 5 bp per unit of turnover, close-to-close forecasts,
  `results/tables/vol_targeting.csv`). GARCH and GJR-GARCH keep realized volatility
  closest to target (mean gap 4.2 vol points over 2018–2026, against 4.8 for the
  combination and 5.1 for Chronos-3 with or without the return). Chronos-3 trades the
  most (turnover 27–28x a year against 16–17x). The fine-tuned Chronos-2 + return and its
  pair with `lhar` change nothing: 4.9 and 4.8 vol points, with the fine-tuned model alone
  trading most of all (33x); the higher reliability in the Model Confidence Set does not
  show up as tighter risk control. No targeting strategy beats buy-and-hold
  on Sharpe over this mostly rising market, and the Sharpe ratios of the forecasts lie
  within 0.07 of each other, against a standard error of about 0.36: better QLIKE does not
  show up as money here.
- **Bitcoin: calibrated foundation models.** Chronos-3 and TimesFM 2.5 lead at 1 day.
- **Longer horizons and recent years: no clear winner.** At 5 and 22 days, and over
  2023–2026, the set widens and calibrated foundation models are usually in it.
- **No sign of memorization.** On November 2025 onward, a window no foundation model can have
  seen, the calibrated foundation models do not lose ground, and the return covariate
  still lowers Chronos-3's 1-day loss on the S&P 500 and Nasdaq by 5–12%.
- **Calibration almost always helps.** Each calibrated foundation-model forecast against
  its own raw version, over 1053 comparisons (window × asset × proxy × horizon × 9 models,
  `results/tables/calibration.csv`): the calibrated loss is lower in 1000, significantly
  lower in 463 (Diebold–Mariano, 5%) and significantly higher in 9; the median loss is
  13% lower (7% at 1 day, 19–22% at 5 and 22 days).

## Status

- [x] Data download and targets
- [x] Classical baselines (historical, EWMA, GARCH, GJR-GARCH, log-HAR, log-HAR with leverage)
- [x] Foundation-model forecasts: Chronos-Bolt, Chronos-2, Chronos-3, TimesFM 2.5, zero-shot
- [x] Scoring on the window no foundation model can have seen (November 2025 onward)
- [x] Evaluation and statistical tests (QLIKE, VaR breaches, Diebold–Mariano, Model Confidence Set)
- [x] Chronos-2 and Chronos-3 with the daily return as a past-only covariate
- [x] Fairness check: classical models with the same inputs and calibration
- [x] Equal-weight combinations of foundation and classical models
- [x] Volatility-targeting backtest
- [x] Losses by volatility regime at the origin
- [x] Value-at-Risk backtests (Kupiec, Christoffersen), normal and conformal
- [x] Case study of the November 2026 sell-off
- [x] Chronos-2 + return, fine-tuned year by year without look-ahead (learning rate 1e-6;
  1e-5 overfits; LoRA ties with the 1e-6 run)
- [ ] Write-up: draft in [docs/writeup.md](docs/writeup.md)

*Research project, not investment advice.*
