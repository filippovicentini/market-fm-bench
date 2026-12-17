# Can time-series foundation models forecast market volatility?

*A benchmark of Chronos and TimesFM against GARCH and HAR on eight markets, 2018–2026*

<!-- Draft. Sources checked on 2026-12-17 (docs/related_work.md): Brini and Goel et al. in
full text, Nguyen from its abstract only. -->

## In short

Time-series foundation models are large neural networks pretrained on many time series
and meant to forecast any new series without training ("zero-shot"). Volatility
forecasting is a hard test for them. It has a forty-year tradition of specialised models,
GARCH and HAR above all, and a clear way to score a forecast.

We forecast the daily volatility of eight markets 1, 5 and 22 trading days ahead, every day
from 2018 to December 2026. We compare four foundation models, zero-shot
and in several improved variants, with five classical models and a naive benchmark, and
judge the differences with Diebold–Mariano tests and the Model Confidence Set. The answer
has six parts:

1. **Zero-shot, the foundation models are good but not the best.** They beat a naive
   forecast clearly, yet GJR-GARCH and a log-HAR model with leverage are ahead at every
   horizon.
2. **Most of the gap is one piece of information.** Volatility rises more after a fall than
   after a rise. The classical models know the sign of each return; the foundation models
   see only the volatility series. Give Chronos-3 the daily return as an extra input and it
   catches up at 1 day: a tie with a classical model that has the same inputs.
3. **Fine-tuning fixes calibration, not skill.** Refitting Chronos-2 each year on the data
   available then repairs the series where it was badly miscalibrated. It still does not
   beat log-HAR. A larger learning rate memorises the 13 training series and makes things
   worse; training only low-rank adapters (LoRA) avoids that but gains nothing more.
4. **Combining is the safest choice.** The average of the fine-tuned foundation model and
   log-HAR is in the set of best models in 85–100% of cases at every horizon, more often
   than any single model. It is not more accurate than the best single model chosen after
   the fact.
5. **As risk forecasts they need a correction, and even then react late.** A Value-at-Risk
   built from any model's forecast with a normal quantile is breached too often. A
   past-only conformal correction fixes that for every model, but the foundation models'
   breaches still come in clusters, which the classical models' do not.
6. **None of this makes money.** In a volatility-targeting strategy the GARCH models keep
   risk closest to target, and the Sharpe ratios of all forecasts are statistically
   indistinguishable.

The weak point of the foundation models is specific, and it shows up in every test: they
are slow to follow volatility up, and once it is high they expect it to stay high. The
classical models react to a fall in prices the same evening and build in the mean
reversion that usually follows a shock.

## The question

A volatility forecast feeds risk limits, option prices and position sizes. The classical
models are small and built on known facts about volatility:

- **GARCH** (Bollerslev, 1986): today's variance depends on yesterday's variance and
  yesterday's squared return.
- **GJR-GARCH** (Glosten, Jagannathan & Runkle, 1993) adds a term for negative returns: the
  *leverage effect*, by which falls raise volatility more than rises.
- **HAR** (Corsi, 2009): tomorrow's volatility is a regression on the average of the last
  day, week and month. It mimics traders who act at different horizons, and in its log
  form it is very hard to beat.

Foundation models take none of this as given. Chronos (Amazon) and TimesFM (Google) are
transformers trained on large collections of series from many domains. They read a window
of past values and output a forecast distribution. If they match the specialised models
without being told anything about finance, that is a strong result; if they do not, it
matters where and why.

## Setup

### Markets and data

Eight daily series from free sources: the S&P 500, Nasdaq Composite, Euro Stoxx 50 and FTSE
MIB indices, Bitcoin, and three UCITS ETFs listed in Milan (iShares Core MSCI World,
Xtrackers MSCI Emerging Markets and iShares EUR Govt Bond 3–7yr). Forecasts start in
January 2018, except for the emerging-markets ETF (March 2021) and the bond ETF (June 2020),
whose clean history is shorter; the last data point is in December 2026.

Free daily data needs care before it can score anything. Early index history often
reports each day's open as the previous close, and early ETF history in Milan is stale, so
each series starts only once its bars are clean. EUR/USD and gold were dropped: their free
daily bars give a range-based variance far from the close-to-close one.

### What is forecast

True volatility is not observed, so forecasts are scored against a *proxy*. We use two:

- **Close-to-close:** the squared daily return. Unbiased but very noisy.
- **Garman–Klass:** built from the day's open, high, low and close. Much less noisy, but it
  can misread a straight-line crash day. On 5 November 2026 the Nasdaq opened at its high
  and closed 5.7% lower; Garman–Klass puts that day at 33% annualised volatility, the
  close-to-close return at 90%.

Indices and Bitcoin are scored on both proxies, and a result counts as robust only if it
holds on both. The ETFs, whose intraday bars are unreliable, are scored on close-to-close
only. That makes 13 asset-proxy series. Each model is fitted on the proxy it is scored
against, and the target at horizon *h* is the sum of the proxy over the next *h* days.

### Models

| Group | Models |
|---|---|
| Naive benchmark | average of the last month |
| Classical | EWMA (RiskMetrics), GARCH(1,1), GJR-GARCH(1,1), HAR, log-HAR with leverage |
| Foundation, zero-shot | Chronos-Bolt Base, Chronos-2, Chronos-3 Base, TimesFM 2.5 |
| Foundation, with the return | Chronos-2 and Chronos-3 with the daily return as a past covariate |
| Foundation, fine-tuned | Chronos-2 with the return, refitted each January (all weights, or LoRA adapters) |
| Combinations | equal-weight averages of a foundation and a classical model |

The foundation models read the last 512 days of the log proxy. For each forecast we take
the mean of the predicted distribution rather than the median, because the mean is what
minimises the loss we use. They are run on a GPU, outside the main pipeline, and write
their forecasts in the same format as the classical models.

The classical models are re-estimated on an expanding window every 63 trading days (about
a quarter) and updated with each day's data in between. GARCH-type models use Student-t
errors.

### Rules against look-ahead

Every forecast uses only data available at its origin date. Three places need care:

- **Calibration.** A zero-shot forecast can be right in shape but wrong in level. Each
  foundation model therefore also enters in a calibrated version: its forecast times a
  scale factor estimated on its own errors over the previous 500 origins only. Calibration
  almost always helps: against its own raw version, the calibrated forecast has a lower
  loss in 1,000 of 1,053 comparisons, significantly lower in 463 and significantly higher
  in 9.
- **Cross-learning.** Chronos can forecast several series jointly. That would let a
  forecast for one asset see another asset's future, so it is switched off.
- **Fine-tuning.** Each year's model is trained only on data up to 31 December of the year
  before and forecasts only that year.

The foundation models may also have seen these prices during pretraining. Chronos-3,
released in December 2026, is the only one that documents a training cutoff (15 January
2025); of the others, the last to be released was Chronos-2, on 20 October 2025. Every
result is therefore also reported on November 2025 onward, a window no model can have
seen.

### Scoring

The loss is **QLIKE** (Patton, 2011), which ranks forecasts correctly even when scored
against a noisy proxy, and penalises forecasting too low more than forecasting too high.
Results are shown as ratios against the naive benchmark: 0.90 means a loss 10% lower.

A difference in average loss is not a result until it survives a test. We use two:

- **Diebold–Mariano tests** of each pair, with a Newey–West variance whose bandwidth is
  chosen from the data (Andrews, 1991). A fixed lag rule rejected a true null 24% of the
  time in our simulations with volatility-like persistence.
- **The Model Confidence Set** (Hansen, Lunde & Nason, 2011) at 10%: the set of models that
  cannot be told apart from the best one.

The test windows are 2018–2026 (about 2,250 daily origins per series; 3,260 for Bitcoin,
which trades every day, and fewer for the two ETFs with shorter histories), 2023–2026
(about 990) and November 2025 onward (about 275).

## Results

### 1. Zero-shot: good, but behind the classical models

Median loss ratio against the naive benchmark over the 13 series (lower is better):

| Model | 1 day | 5 days | 22 days |
|---|---|---|---|
| EWMA | 0.97 | 0.91 | 0.91 |
| GARCH | 0.92 | 0.80 | 0.69 |
| GJR-GARCH | **0.90** | 0.78 | 0.70 |
| HAR | 0.95 | 0.79 | 0.71 |
| Log-HAR with leverage | 0.91 | **0.72** | **0.68** |
| Chronos-Bolt | 0.95 | 0.83 | 0.87 |
| Chronos-2 | 0.95 | 0.86 | 0.88 |
| Chronos-3 | 0.93 | 0.80 | 0.82 |
| TimesFM 2.5 | 0.94 | 0.82 | 0.82 |
| Chronos-3 + return | 0.91 | 0.82 | 0.83 |
| Chronos-2 + return, fine-tuned | 0.91 | 0.82 | 0.81 |
| Fine-tuned + log-HAR, average | **0.90** | 0.74 | **0.67** |

*2018–2026; foundation models calibrated on past data only.*

Every foundation model beats the naive forecast, and Chronos-3 is the best of them. None
reaches GJR-GARCH or log-HAR. The gap is small at 1 day and grows with the horizon: at 22
days the best zero-shot model loses about 20% more than log-HAR.

![Loss ratios by model and asset](../results/figures/loss_heatmap.png)

*Loss ratios against the naive benchmark; indices and Bitcoin on Garman–Klass, ETFs on
close-to-close. Left: 1 day ahead, 2018–2026. Right: 5 days ahead from origins in November
2026, a case study too short for tests.*

Zero-shot errors are not spread evenly. On the bond ETF and the emerging-markets ETF the
zero-shot models lose to the naive benchmark (ratios 1.02–1.70), because the level of
their forecasts is off. On Bitcoin, the calibrated Chronos-3 and TimesFM 2.5 lead at 1 day.

### 2. The leverage effect explains most of the gap

At 1 day on equity indices, among the classical and zero-shot models, GJR-GARCH is often
the only one in the Model Confidence Set. It is also the only one that knows the sign of
each return. If that is why it wins, a
foundation model given the same information should catch up.

Chronos-2 and Chronos-3 accept *past covariates*: extra series they can read but do not
forecast. We pass the daily return as one, aligned so that a forecast never sees a return
after its origin. Over 2018–2026 this lowers Chronos-3's 1-day loss on the equity indices
by 3–4% on close-to-close and 6–8% on Garman–Klass.

The pattern is the one the hypothesis predicts. The gain appears where a leverage effect
exists (equity indices) and not where it is weak or absent (Bitcoin, government bonds,
emerging markets). It holds on the unseen window, where the return still lowers Chronos-3's
1-day loss on the S&P 500 and Nasdaq by 5–12%.

### 3. With the same information, a tie

Against GJR-GARCH, Chronos-3 + return now ties on close-to-close and wins on Garman–Klass.
That comparison is not fair: GJR-GARCH sees only returns, not the daily range the
Garman–Klass proxy is built from.

The fair opponent is **log-HAR with leverage** (Corsi & Renò, 2012). It is fitted on the
proxy itself and on the negative part of past daily, weekly and monthly returns: the same
information Chronos-3 + return receives. At 1 day the two are within 4% of each other on
every index and proxy over 2018–2026, and which of them makes the Model Confidence Set
depends on the other models in the comparison: neither is clearly better. At 5 and 22 days
log-HAR is ahead.

We also checked that calibration is not the hidden advantage. GJR-GARCH rescaled with the
foundation models' own calibration changes its 1-day loss by less than 1% on most series.

### 4. Fine-tuning fixes calibration, not skill

Fine-tuning adapts a pretrained model to new data. Here it must not look ahead, so we
fine-tune Chronos-2 + return ten times: each January from 2017 to 2026, on all 13 series
up to 31 December, and use each model only for the year that follows. Each fit takes
1,000 steps at the library's default learning rate (1e-6), about seven minutes on one
consumer GPU (RTX 5070 Ti). Chronos-3 cannot be fine-tuned with the current library
(chronos-forecasting 3.0.0).

The fine-tuned model beats its zero-shot version on every series at 1 day. The size of the
gain depends on how wrong the zero-shot model was:

| Series | Zero-shot, with return | Fine-tuned |
|---|---|---|
| EUR Govt Bond 3–7yr | 1.31 | 1.00 |
| MSCI Emerging Markets | 1.41 | 0.97 |
| MSCI World | 1.06 | 0.91 |
| Equity indices and Bitcoin | | 1–4% better |

*1-day loss ratio against the naive benchmark, close-to-close, 2018–2026.*

At 5 and 22 days the gain is 3–8%, and it holds on the unseen window. Against the
classical models, however, nothing changes: a tie with log-HAR at 1 day (within 4% on 12
of 13 series) and 9–27% behind it at longer horizons.

**A larger learning rate overfits.** The same run with a tenfold learning rate (1e-5)
drives the training loss much lower, and the forecasts get worse: 14–17% higher loss than
the default run at 1 day over 2018–2022, and up to 45% at 22 days. It loses even to the
zero-shot model. The damage is worst in the early years, when each fit has the least data,
and the final training loss rises year after year as the data grow. With only 11–13
series to learn from, the model memorises them.

**Training fewer weights avoids that.** LoRA trains small low-rank adapters in place of
all the weights (the library's default configuration, at the learning rate the library
recommends for it, 1e-5). Same yearly schedule, same 1,000 steps, about ten minutes a year.
At the learning rate where full fine-tuning overfits, LoRA does not: it is 10–23% better
than the full 1e-5 run over 2018–2026 and beats zero-shot Chronos-2 + return on every
series at 1 day. But it is no better than full fine-tuning at the default rate. Over
2018–2026 the two are within about 1% of each other in the median at every horizon; over
2023–2026 LoRA is slightly but consistently behind (1.4% at 1 day, worse on all 13
series). It also repairs the bond ETF less (loss ratio 1.07 against the naive benchmark,
against 1.00). Against log-HAR the picture does not change: a tie at 1 day (within 4% on
11 of 13 series) and 7–18% behind at 5 and 22 days. Two different ways of fine-tuning end
in the same place, which suggests the limit is the 13 series, not the recipe.

### 5. Combining: the most reliable forecast, not the most accurate

Two forecasts with similar accuracy but different errors average to a better one (Bates &
Granger, 1969). Equal weights need no estimation, so they cannot look ahead.

The average of the fine-tuned Chronos-2 + return and log-HAR beats both of its parts at 1
day: 2% below the fine-tuned model and 1.4% below log-HAR in the median, and below log-HAR
on 85% of series. It is in the Model Confidence Set in 85% of cases at 1 day, 100% at 5 days
and 92% at 22 days, in both 2018–2026 and 2023–2026. No single model comes close to that
at every horizon.

Two checks keep this in proportion:

- The combination is not more accurate than the best single model for each series, chosen
  after the fact: it stays within 1% of it. Its value is that nobody knows in advance which
  model that will be.
- Averaging two foundation models (fine-tuned Chronos-2 and Chronos-3, both with the
  return) does not work: up to 27% behind the best single model at 22 days. Their errors
  are too alike to cancel. A classical partner is what makes the combination work.

### 6. Where they lose: mean reversion after a shock

An average can hide a model that wins in calm markets and loses in turbulent ones. We
split each forecast origin by what was known that day: the volatility of the last month,
in terciles (calm, normal, turbulent), and whether the last week was above the month
(rising) or below it (falling). The comparison is against log-HAR with leverage.

At 1 day there is no regime where the foundation models win. Chronos-3 + return and the
fine-tuned Chronos-2 + return are within 4% of log-HAR everywhere. They are slightly better
when volatility is falling (ratio 0.99) and slightly worse when it is rising (1.02–1.03):
they follow a rise a little late.

At 22 days from a turbulent origin they lose clearly: 41% higher loss, and significantly
worse in 5–6 of 13 series. They forecast too high, as if the turbulence would last. Their
median log ratio of forecast to outcome is 0.51–0.57, against 0.31 for log-HAR, which
builds in the mean reversion that usually follows a shock. A classical model has this
property by construction; a foundation model has to learn it, and fine-tuning on 13 series
does not teach it.

### 7. Value-at-Risk: usable after a correction, but breaches cluster

A volatility forecast is often used to set a Value-at-Risk (VaR): the loss that should be
exceeded on only 1% (or 5%) of days. The foundation models forecast variance, not the
distribution of returns, so we build the 1-day VaR the same way for every model from its
close-to-close variance forecast, in two ways:

- **Normal:** the normal quantile times the forecast volatility.
- **Conformal:** the empirical quantile of past returns divided by the volatility that was
  forecast for them, over the last 500 days (split conformal prediction on a normalised
  score, also known as filtered historical simulation). It uses past data only.

Each VaR is checked with the Kupiec (1995) test, which asks whether breaches happen on 1%
of days, and the Christoffersen (1998) test, which asks whether they arrive independently
or in clusters. VaR forecasts are compared with the pinball loss. Each asset is scored on
one common sample of dates; the burn-in periods move its start to early 2019.

**With a normal quantile every model breaches too often at 1%**, because daily returns
have fatter tails than the normal: a median of 1.9–2.1% of days for GARCH, GJR-GARCH and
the foundation models, and the Kupiec test rejects in 6–8 of the 8 assets. Log-HAR with
leverage breaches less (1.3%), but only because its forecasts run higher on average; at 5%
the same level makes it too cautious (3.9% of days). GJR-GARCH with its own Student-t
quantiles does better (1.6%) but is still rejected in 5 of 8 assets.

**The conformal step brings every model close to target**: 1.1–1.4% of days at 1% and
5.0–5.1% at 5%. Kupiec no longer rejects any classical model, and rejects the foundation
models in 1–3 of 8 assets.

**It does not fix clustering.** A breach cluster means the forecast was too low for
several days in a row: the model reacted late to a rise in volatility. The Christoffersen
independence test rejects the 1% conformal VaR in 3–5 of 8 assets for the zero-shot
foundation models, against none for GJR-GARCH and log-HAR. The return covariate and
fine-tuning reduce this to 2–4 of 8; the average of the fine-tuned model and log-HAR to 1.
It is the same weakness seen in sections 6 and 10: a calibration can move the level of a
forecast, but not the speed at which it reacts.

![1% VaR from each variance forecast: coverage and clustering](../results/figures/var_backtest.png)

**Accuracy follows the volatility results.** With the conformal VaR, log-HAR and its
average with the fine-tuned model have the lowest pinball loss (0.98–0.99 of GJR-GARCH with
its own quantiles, at 1%); the fine-tuned and return-aware foundation models are 2–5%
behind and the zero-shot ones 6–12%. At 5% the zero-shot foundation models are
significantly worse than GJR-GARCH (Diebold–Mariano, 5%) in 6 of 8 assets, the fine-tuned
model in 2. On the unseen window each asset has 0–10 breaches at 1% (median 3), too few for
these tests to say anything.

### 8. No economic value

Does a better forecast make money? Each evening a volatility-targeting strategy sets its
position to *target volatility / forecast volatility*, capped at 2x, with 5 basis points of
cost per unit traded.

| Forecast | Gap to target (vol points) | Turnover (x per year) | Sharpe |
|---|---|---|---|
| GARCH / GJR-GARCH | **4.2** | 16–17 | 0.43 |
| Fine-tuned + log-HAR | 4.8 | 24 | 0.42 |
| Chronos-2 + return, fine-tuned | 4.9 | 33 | 0.39 |
| Chronos-3 + return | 5.1 | 28 | 0.39 |
| Buy and hold | | | 0.51 |

*2018–2026, mean over the eight assets.*

The GARCH models keep risk closest to target and trade least. The foundation models trade
up to twice as much, because their forecasts move more from one day to the next. No
strategy beats buy-and-hold on Sharpe over this mostly rising market, and the differences
between forecasts (at most 0.07) are far below the standard error of a Sharpe ratio over
nine years (about 0.36).

The two rankings differ for a reason. QLIKE rewards getting each day's level right.
Volatility targeting rewards forecasts that are also smooth, since every change in the
forecast is a trade.

### 9. No sign of memorisation

On November 2025 onward, prices no model can have seen in pretraining, the calibrated
foundation models do not lose ground to the classical ones, and every effect above
(the return covariate, fine-tuning, the combination) keeps its sign. At least at the
level these tests can detect, the zero-shot results are not explained by pretraining on
the test data.

### 10. Case study: the November 2026 sell-off

November 2026 is the sharpest test in the sample, and it falls after every model's
pretraining data. It came in three steps:

- **5 November**, an AI-led sell-off in the US: the Nasdaq fell 5.7% and the S&P 500 4.5%,
  the emerging-markets ETF 4.5%, while the Euro Stoxx 50 lost only 0.5%.
- **20 November**, a global fall: the Nasdaq lost 5.4%, emerging markets 5.2%, the Euro
  Stoxx 50 2.9%.
- **23 November**, a whipsaw rebound: the Nasdaq gained 6.3%, emerging markets 6.8%.

Then, for Bitcoin alone, a 15% fall on 4 December. The government bond ETF barely moved
throughout.

We split the 1-day forecasts into three phases set by the calendar of the events: before
(1 October to 4 November), shock (5 to 24 November) and after (25 November to early
December, the last data available). With 9–25 days per phase this is a description, not a
test.

![Forecast level against realized variance, by phase](../results/figures/november_bias.png)

**Every model forecast too little during the shock and too much after it.** In the shock
phase the median forecast variance of every model but the naive one was 16–30% below what
was realized; after it, 24–44% above. That is what a fast shock does to any forecast
built from the past. The differences are in how much, and in how quickly each model
reacted.

**Without the return, a foundation model barely reacts to a crash.** On the evening of 5
November, zero-shot Chronos-3 raised its forecast for the Nasdaq's next-day volatility by
15% on the Garman–Klass proxy, where the crash day looks mild (see the Setup section).
GJR-GARCH raised it by 73%. With the return as an input, Chronos-3 raised it by 97%:

| Evening of | Series | GJR-GARCH | Log-HAR | Chronos-3 | Chronos-3 + return | Fine-tuned |
|---|---|---|---|---|---|---|
| 5 Nov | Nasdaq, Garman–Klass | +73% | +70% | +15% | +97% | +88% |
| 5 Nov | S&P 500, Garman–Klass | +153% | +101% | +25% | +105% | +76% |
| 20 Nov | Euro Stoxx 50, Garman–Klass | +41% | +29% | +10% | +44% | +60% |
| 4 Dec | Bitcoin, Garman–Klass | +51% | +61% | +40% | +91% | −22% |

*Change in the forecast volatility for the next day, made the evening of the fall,
against the one made the evening before (`results/tables/november_reactions.csv`).*

As a result, zero-shot Chronos-3 had a 31% higher loss than log-HAR during the shock, the
worst of the models apart from the naive one. The return covariate cut that gap to 9%, and
fine-tuning to 8%. Over the same days GJR-GARCH lost 11% to log-HAR.

**After the shock the ranking changes.** As volatility fell back, GJR-GARCH kept the
highest forecasts (44% too high in the median) and lost 28% to log-HAR. Chronos-3 + return
was the closest to the realized level and slightly better than log-HAR (loss ratio 0.97).
At 1 day, then, Chronos-3 + return did not overshoot more than the classical models after
this shock; the fine-tuned model overshot about as much as GJR-GARCH (42%). The
overshoot found in section 6 is a 22-day effect, and two weeks of data after the shock
are too few to see it.

**The combination was the most even.** The average of the fine-tuned model and log-HAR
stayed within 1% of log-HAR in every phase (0.99–1.01), as the full-sample results
predict.

**Bitcoin's fall on 4 December is a warning about fine-tuning.** After a 15% fall the
fine-tuned model *lowered* its Garman–Klass forecast by 22% and left its close-to-close
forecast unchanged, while every other model raised both. One event proves little, but it
is the kind of behaviour a fine-tune on 13 series, 11 of them far calmer than Bitcoin,
can produce.

## What this means

- **For forecasting volatility today,** a well-specified log-HAR with leverage, or
  GJR-GARCH, remains the model to beat. It is cheap, transparent and at least as accurate.
- **Foundation models are a credible second opinion.** With the right input (the return)
  and past-only calibration, they tie with the best classical models at 1 day, and their
  errors differ enough to make a combination with a classical model the most reliable
  forecast we tested.
- **What they need is information and structure, not just scale.** Their gains came from
  an input they were missing (the sign of the return) and from correcting their level
  (calibration, fine-tuning). Their remaining weakness, mean reversion after shocks, is
  something the classical models are built to know.
- **Fine-tuning on a handful of series is fragile.** At the default learning rate it
  helps; at a learning rate ten times larger it overfits. LoRA is robust to the larger
  rate but lands where the default run does. Any fine-tuning result should show the
  learning rate was not chosen on test data.
- **For risk, calibrate the tails on past data, whatever the model.** A normal quantile on
  any of these forecasts understates the 1% VaR; a past-only conformal step fixes the
  coverage for all of them. It cannot make a slow forecast fast, so check that breaches
  do not cluster.

## Limitations

- **Eight markets, 13 series.** Results on individual stocks, currencies or commodities may
  differ, and a larger universe would give fine-tuning more to learn from.
- **Daily proxies.** Realized variance from intraday returns is a much less noisy target,
  and would let smaller differences show. Free intraday data of reliable quality is no
  longer available for these markets.
- **Two fine-tuning recipes.** Full fine-tuning at two learning rates and LoRA, all at
  1,000 steps a year. Other schedules, more steps or more training series could change the
  picture; that both recipes end at the same accuracy points to the number of series.
- **One run per fine-tuning setting.** Fine-tuning is random (the order of training
  windows), and we did not repeat runs with other seeds. Differences of a few percent
  between fine-tuned variants, such as LoRA against full fine-tuning, may be within that
  noise; the overfitting at the larger learning rate is far larger.
- **Model selection.** Several models and settings were tried. The combinations, the
  learning-rate check, LoRA and the VaR backtests were added after earlier results were
  known; we report every variant we ran, including those that failed.
- **Volatility only.** We do not forecast returns, and the VaR is built from the variance
  forecast, not from a forecast distribution of returns.
- **Model Confidence Set membership depends on the models compared.** Adding a model moves
  the shares by a few points; the loss ratios do not move.

## Related work

The closest study is Brini (2026), which compares nine zero-shot foundation models with
HAR-type and other econometric models on 50 assets, using realized variance from
5-minute returns. It finds that foundation models do not beat econometric models as a
class; the small TTM model is the only one ahead of log-HAR at every horizon, by 1–2%.
Two of its findings match ours: TTM's edge comes mostly from the level of its forecasts
and disappears when every model's level is adjusted, and fine-tuning TTM and Sundial
(including with low-rank adapters) does not improve them consistently. That study has no
GARCH-type models, and its foundation models see no covariates. Nguyen finds that in
volatility targeting on 45 ETFs and cryptocurrencies, zero-shot foundation models beat
log-HAR but not GJR-GARCH, in line with section 8. Goel et al. (2025) report that
incremental fine-tuning is essential for TimesFM on 21 stock indices, and that the
fine-tuned model outperforms the econometric models in Diebold–Mariano and
Giacomini–White tests. Our contribution is to test *why* the classical models win, by
giving a foundation model the missing input and the classical models the same inputs and
calibration, and to evaluate on a window that pretraining cannot have seen. Notes and
links are in [related_work.md](related_work.md).

## Reproduce

All code, tables and figures are in this repository. The classical models run on a laptop
CPU in about 15 minutes. The foundation models run on a free Colab GPU or any recent
NVIDIA card; fine-tuning takes 70–100 minutes per variant on an RTX 5070 Ti. The
[README](../README.md) lists every step.

## References

- Andrews, D. W. K. (1991). Heteroskedasticity and autocorrelation consistent covariance
  matrix estimation. *Econometrica*, 59(3), 817–858.
- Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. *Operational
  Research Quarterly*, 20(4), 451–468.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity.
  *Journal of Econometrics*, 31(3), 307–327.
- Brini, A. (2026). Forecasting realized volatility with time series foundation models: a
  comparison with econometric benchmarks. arXiv:2607.05291 (v2).
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic
  Review*, 39(4), 841–862.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility.
  *Journal of Financial Econometrics*, 7(2), 174–196.
- Corsi, F., & Renò, R. (2012). Discrete-time volatility forecasting with persistent
  leverage effect and the link with continuous-time volatility modeling. *Journal of
  Business & Economic Statistics*, 30(3), 368–380.
- Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the
  expected value and the volatility of the nominal excess return on stocks. *Journal of
  Finance*, 48(5), 1779–1801.
- Goel, A., Pasricha, P., Magris, M., & Kanniainen, J. (2025). Foundation time-series AI
  model for realized volatility forecasting. arXiv:2505.11163.
- Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set.
  *Econometrica*, 79(2), 453–497.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models.
  *Journal of Derivatives*, 3(2), 73–84.
- Nguyen, C. Time-series foundation models and econometrics in volatility and tail-risk
  forecasting. SSRN working paper 7756621.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies.
  *Journal of Econometrics*, 160(1), 246–256.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*.
  Springer.
