# Related work and ideas to try

Notes from a literature search on 2026-12-16, checked against the sources on 2026-12-17.
**Read status:** Brini (v2) was read verbatim through Section 9 (appendices only in part);
Goel et al. verbatim except Section 7.2–8 (Table 3, the test discussion and the
conclusion), whose numbers stay unverified; Nguyen only through its abstract (SSRN blocks
automated reading).

## Closest papers

### Brini (2026), *Forecasting Realized Volatility with Time Series Foundation Models: A Comparison with Econometric Benchmarks*
[arXiv 2607.05291](https://arxiv.org/abs/2607.05291), v2 Nov 2026. The closest design to ours.

- 50 assets from VOLARE (40 US equities, 5 FX, 5 futures), 5-minute realized variance,
  horizons 1, 5, 22 days.
- 9 zero-shot foundation models (Chronos-Bolt S/B, Moirai 2.0, Moirai-MoE, Lag-Llama,
  TimesFM 2.5, Toto, Sundial, TTM) against HAR-family models, ARFIMA, MEM. **No GARCH or
  GJR-GARCH, no covariates.**
- QLIKE, DM tests, MCS at 10%: the same toolkit as ours.
- Foundation models get "a rolling context window of 1,000 daily realized volatility
  observations as input, with no additional covariates" (TTM: 512).
- Finding: foundation models do not beat econometrics as a class. TTM (<1M parameters) is
  the only one below Log-HAR at every horizon: QLIKE ratio 0.984 / 0.989 / 0.988 at 1 / 5 /
  22 days (Table 6). TimesFM 2.5: 0.997 / 1.060 / 1.149; Chronos-Bolt-B 1.065 / 1.088 / 1.180.
- TTM's edge "comes mostly from the level of its forecasts, since it disappears when we
  adjust the level of every model's forecasts" (daily and weekly horizons).
- Fine-tuning TTM and Sundial (all weights, or LoRA on Sundial) on US stock volatility up to
  2021 does not improve accuracy consistently in 2022–2026: the same as our fine-tuning.
- MCS at 10% (range statistic, moving-block bootstrap, block 22, B = 10,000). TTM alone is in
  the MCS for 100% of assets at every horizon (Table 8); with combinations in the candidate
  set, 90 / 98 / 96% (Table 16).
- Pretraining leakage: finance and economics are at most 0.09% of documented pretraining
  observations (1.02% for Sundial); a split at each model's weight-file date finds no
  effect (none of 27 tests significant at 5%).

### Nguyen, *Time-Series Foundation Models and Econometrics in Volatility and Tail-Risk Forecasting*
Cuong Nguyen, [SSRN 7756621](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7756621),
year not confirmed. Abstract only.

- Zero-shot Chronos-Bolt (small, tiny) and TimesFM 2.5 against eight econometric models
  (random walk to GJR-GARCH) on 45 ETFs and cryptocurrencies, at daily, weekly and monthly
  horizons, with tail risk and volatility targeting.
- **In volatility targeting**, the foundation models beat Log-HAR but not GJR-GARCH or the
  ex-ante best econometric model; the edge is mainly TimesFM's and disappears at the
  monthly horizon. This is an economic result, not a forecast-accuracy one: it matches our
  volatility-targeting result (GARCH models closest to target).

### Goel, Pasricha, Magris & Kanniainen (2025), *Foundation Time-Series AI Model for Realized Volatility Forecasting*
[arXiv 2505.11163](https://arxiv.org/abs/2505.11163).

arXiv preprint, v1 only (16 May 2025).

- TimesFM 2.0 on 21 indices (Oxford-Man Realized Library, 5-minute realized variance,
  2000–2021), 1 day ahead; context 64, 128 or 512 days.
- **Incremental fine-tuning**: "linear probing where only the core layer parameters were
  updated, but the transformer layers were kept fixed", refit three times on successive
  blocks of data. The abstract calls it "essential" and says the fine-tuned variants
  "statistically outperform traditional models" (Diebold–Mariano, Giacomini–White).
- The zero-shot model is "a reasonable baseline"; with a 512-day context it "performs well
  in Qlike and sMAPE", with shorter contexts it is weaker.
- Best overall: log target, 64-day context, fine-tuned (TFM64IL-log). The text is not
  consistent on which model is best under QLIKE (TFM64IL-log in one place, TFM512PT and
  TFM512IL in another), and Table 3's numbers were not read verbatim: do not quote a
  QLIKE gain over HAR from this paper.

### Also relevant
- Rahimikia, Ni & Wang (2025), [arXiv 2511.18578](https://arxiv.org/abs/2511.18578): on
  returns of 94 countries, off-the-shelf foundation models do poorly; models pretrained
  from scratch on financial data help.
- [arXiv 2610.00589](https://arxiv.org/abs/2610.00589): simulation comparison of TimesFM-3
  and classical models.

## Techniques that raise foundation-model performance

| Technique | Source | Status here |
|---|---|---|
| Log-variance input | Brini, Goel | done (`run_fm.py`) |
| Mean of the predictive distribution, not the median (QLIKE-optimal) | Brini | done (`to_cumulative_variance`) |
| Past-only rescaling of the forecast level | Brini (250 forecasts) | done (`_cal`, 500 origins) |
| Past returns as a covariate | none of the above | done (`*_ret`): Chronos-3 catches up with GJR-GARCH on equity indices at 1 day, and ties with log-HAR with leverage, which has the same inputs |
| Equal-weight combination of a foundation model and an econometric model | Brini (TTM + Log-HAR in the MCS for 98–100% of assets) | done (`combine.py`): at 1 day as good as the best single model and most often in the MCS. With the fine-tuned Chronos-2 + return in place of Chronos-3 (`combo_ft_lhar`) it is in the MCS in 85–100% of cases at every horizon, the most reliable forecast here, but still no more accurate than the best single model |
| More models: TTM first, then Sundial, Moirai 2.0 | Brini | **to try**: TTM is small and fast |
| Incremental fine-tuning | Goel et al. | done for Chronos-2 + return (`*_ft`, refit each January on data up to then): fixes the miscalibrated bond and emerging-market series, 2–4% better than zero-shot on the indices, still a tie with log-HAR at 1 day and behind it at 5 and 22 days. Chronos-3 cannot be fine-tuned yet (`fit` not implemented in chronos-forecasting 3.0.0). A tenfold learning rate (1e-5) overfits the 11–13 training series and loses to both the 1e-6 run and zero-shot. LoRA at 1e-5 (`*_ft_lora`) does not overfit but ties with the 1e-6 run (within 1% over 2018–2026, 1–6% behind over 2023–2026): the recipe is not the limit |
| Tail risk: VaR from the variance forecast, with a past-only conformal correction | Nguyen (tail risk; abstract only, method unknown) | done (`risk.py`): conformal brings every model to nominal coverage, but the zero-shot foundation models' 1% breaches cluster in 3–5 of 8 assets (0 for GJR-GARCH and log-HAR); fine-tuning and the return reduce this, combining with log-HAR most |
| Context length chosen on a validation period before the test | Brini | to consider |
| Winsorizing forecasts to the past range | Brini | to consider |

## What sets this benchmark apart

- GJR-GARCH among the benchmarks, the strongest model at 1 day on equity indices here.
- The return-as-covariate test (`*_ret`).
- Chronos-2 and Chronos-3, newer than the models in these papers.
- A dated window no model can have seen (November 2025 onward).
- European indices and UCITS ETFs, on free daily data with two variance proxies.
