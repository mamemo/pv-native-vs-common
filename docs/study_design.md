# Study design: native-rate vs common-grid models for 1–60 min PV power forecasting

## 1. Objective

We forecast the AC power of one utility-scale PV plant in the UAE (1640 MWac) every
minute, for each of the next 60 minutes. The inputs have different native sampling rates:

| Input group | Series | Native rate |
|---|---|---|
| Power history | active power (as clear-sky index k*) | 1 min |
| Irradiance | plane-of-array and global horizontal irradiance (clear-sky indices) | 1 min |
| Weather | temperature, humidity, wind speed, wind direction (sin, cos) | 1 min |
| Satellite | infrared brightness temperature (IRBT) | 30 min, instantaneous |
| Reanalysis | 23 MERRA-2 aerosol, dust and cloud fields | 60 min, hourly averages |

Common forecasting models need every input on one time grid. Two kinds of choices are therefore mixed
whenever a model is compared: the model itself, and how the inputs are put on a common grid. This study
separates the two. It asks:

1. **Do models that take every input at its own rate (HyperIMTS, ReIMTS) forecast better than strong
   multivariate grid models (iTransformer, TSMixer, Crossformer)?** The comparison is made with the
   inputs in the same form for every model (regimes i and ii) and with the native-rate models on raw
   observations (regime iii).
2. **For a fixed model, does the input regime matter?** Averaging every input to a coarse common
   resolution (i) loses the 1-min detail; forward-filling everything to 1 min (ii) keeps the detail but
   repeats each slow value many times; native rates (iii) keep the observations as they are.
3. **Where do the differences appear?** By forecast horizon, on ramp events, by sky condition
   (low, medium or high day-level variability), in the calibration of the prediction intervals, and
   against the computational cost.

## 2. Models

Every model predicts, for each of the 60 horizons, three quantiles (10 %, 50 %, 90 %) of the clear-sky
index k* = power / clear-sky power. It is trained with the pinball loss, and its forecasts are turned
back into MW by multiplying by the clear-sky power at the target minute. All trained models share
the same output head: a median plus two positive offsets, so the quantiles cannot cross.

| Model | Type | Input form | Regimes |
|---|---|---|---|
| Smart persistence | reference, no training | power history only | one run (same in all regimes) |
| iTransformer | Transformer, one token per series | 1-min grid | i, ii |
| TSMixer | all-MLP, time mixing + channel mixing | 1-min grid | i, ii |
| Crossformer | Transformer, two-stage attention over time segments and series | 1-min grid | i, ii |
| HyperIMTS | hypergraph over observations, time stamps and series | observation set | i, ii, iii |
| ReIMTS (GraFITi backbone) | recursive multi-scale graph model | observation set | i, ii, iii |

- **Smart persistence.** The current k* is held for every horizon, so the forecast follows the
  clear-sky curve. The k* estimate (last value, 5-min or 15-min mean) is chosen per horizon on the
  validation block. The quantile offsets are percentiles of its errors on the training block.
- **Grid models.** These are the PyOmniTS implementations with the original embeddings, encoders and
  mixing blocks, and only the output layer replaced by the quantile head. Each input window is
  normalised per series, and the median is produced in the normalised units of the k* series.
  Every series is an input, so the power forecast can use every covariate, not just its own history.
- **Native-rate models.** These are the authors' PyOmniTS modules. Their input is the set of
  observations in the 120-min context window: each observation has its value, its time stamp and its
  series. They use a **temporal-support embedding**: for each series, its (sampling interval,
  averaging window) in the current regime passes through log1p and a 2-layer MLP, and is added to the
  observation encoding. The last layer starts at zero, so training starts from the plain model.
- **HyperIMTS in its reduced form.** HyperIMTS is used without its observation-to-observation
  self-attention: the observations still exchange information through the time-stamp and series
  hyperedges, and the series hyperedges still attend to each other. PyOmniTS provides this form as its
  own fallback when that step does not fit in memory. It is used in every regime for three reasons:
  - With the self-attention on, training diverged in all three regimes (training losses up to 10⁵
    within a few epochs, best epochs 1–15) at the shared learning rate; without it, training is stable.
  - The self-attention holds a matrix of size (observations per window)², about 3,900² per window in
    regime (ii), which needs batches of 8 and about 2–4 times the training time.
  - The HyperIMTS settings were most likely searched in this form (see section 8).

## 3. Input regimes

Power history is always kept at 1 min.

- **(i) common 60 min** (`coarse60`): every other input is averaged into clock-aligned hourly bins.
  A bin's value becomes available at the end of the bin. The 30-min satellite series is averaged to
  60 min, and the hourly reanalysis is unchanged.
- **(ii) common 1 min** (`ffill_1min`): every input is forward-filled onto the 1-min grid, using the
  latest available value.
- **(iii) native rates** (`native`): every observation is kept at its own time stamp. Only the
  native-rate models can take this form.

Grid models read regimes (i) and (ii) as a [120 min × series] matrix on the 1-min grid, forward-filled
in both cases. Native-rate models read them as observation sets: in (i), one observation per hour per
slow series; in (ii), one per minute per series. Only data available at the issue time enter a sample:
sensors immediately, satellite images at scan time, and reanalysis hours at the end of the hour.

## 4. Data, folds and validation

- **Period:** May 2023 to October 2025. Gulf time (UTC+4) throughout.
- **Cleaning:**
  - Gaps up to 60 min are interpolated; for longer gaps, only the missing time stamps are dropped.
  - Curtailment, long gaps and one data artefact are marked as excluded periods. A forecast is
    skipped if its input or target window overlaps one.
- **Samples:** one issue time per minute with the sun above 10°. The context is 120 min and the
  forecast covers 60 one-minute steps. Training uses every 5th issue time, with the offset moved by
  one minute each epoch. Validation uses every minute.
- **Walk-forward validation, expanding window, 3 folds:**

  | Fold | Training | Validation | Test (held out) |
  |---|---|---|---|
  | 1 | 2023-05-18 to 2024-04-30 | May–Jul 2024 | Aug–Dec 2024 |
  | 2 | up to 2024-09-30 | Oct–Dec 2024 | Jan–May 2025 |
  | 3 | up to 2025-02-28 | Mar–May 2025 | Jun–Oct 2025 |

  Each fold has its own clear-sky model, k*, input normalisation, smart-persistence choice, early
  stopping and weights. Ramp and sky-class definitions are fitted once on fold 1's training days.
  Every choice (settings, checkpoints) is made on the validation blocks. The
  test blocks are read once, at the end, by `09_test.sh` (section 10).
- **One seed (0)** per run. Results are reported per fold and pooled (mean ± std over folds). A
  difference is **consistent** if it has the same sign in all three folds.

## 5. Training and tuning

- **Shared protocol:**
  - AdamW: learning rate 1e-3, weight decay 0.01.
  - 5 % linear warm-up, then cosine decay.
  - bfloat16 autocast, with the head and loss in float32.
  - Batch 32.
  - Up to 100 epochs, stopping after 10 epochs without a better validation pinball loss. The best
    checkpoint is kept.
- **Grid baselines:** random search on fold 1, **separately for each regime**.
  - 10 trials per regime, each capped at 10 epochs (cosine over the 10 epochs). Trial 0 is the
    authors' default setting.
  - Only architecture settings are searched; the optimiser is fixed.
  - The best trial's settings are used unchanged on all three folds of that regime.
- **Native-rate models:** settings from an earlier 20-trial search on fold 1 (regime iii, up to
  20 epochs per trial), not retuned:
  - HyperIMTS: d_model 256, 2 layers, 4 heads.
  - ReIMTS: d_model 256, 2 layers, 2 heads, sub-spans of 90 min.
- **Temporal-support embedding:** on in every regime (hidden width 32), except ReIMTS (iii) (section 9).
- **Smaller batches where memory requires it.** Gradient accumulation keeps every optimiser step at
  32 samples, as in the search; evaluation batch sizes do not change results.
  - ReIMTS: batches of 16 with accumulation over 2, in every regime. Regime (ii) holds about 3,900
    observations per window and does not fit at 32 on a 16 GB GPU.
  - HyperIMTS: batch 32 in every regime (reduced form, section 2).

## 6. Evaluation

The same scores are computed for every run on the validation block of each fold, in MW against the
measured power, on target minutes with the sun above 10°.

- **Horizons:** each of the focus horizons 1, 5, 10, 15, 30, 45 and 60 min, and all 60 horizons together.
- **Point scores** (of the median): RMSE, MAE, nRMSE (% of 1640 MW), bias, wMAPE, MARRE, R².
- **Probabilistic scores:**
  - Pinball loss, and CRPS approximated as 2 × the mean pinball loss over the three quantiles.
  - Coverage of the 10–90 % band (target 80 %).
  - The share of measured values below each quantile.
- **Skill** against smart persistence: 1 − RMSE / RMSE of smart persistence.
- **Ramp samples:** forecasts whose target window contains a ramp. A ramp is a change larger than the
  99th percentile of fold-1 training changes, over 5-min and 15-min windows.
- **Sky conditions:** each day is classed by its variability index, the standard deviation of the
  1-min changes of k* over its daylight minutes. Thresholds come from the fold-1 training days
  (`configs/sky_classes.yaml`):
  - **low** variability: index ≤ 0.0067, the valley of the bimodal histogram of the log index (Otsu).
  - **medium** variability: in between.
  - **high** variability: index > 0.0261, the 90th percentile.

  Every score, and the ramp subsets, is repeated per class. A forecast belongs to the day of its
  issue time.
- **Forecast analysis:**
  - Median forecasts against measured power for five validation days per class and fold, at 15 and
    60 min ahead and at 1, 5 and 10 min.
  - Calibration of the quantiles.
- **Efficiency profiling:**
  - Parameters.
  - Forward FLOPs per forecast.
  - Observations per input window.
  - Single-window latency and batch throughput.
  - Time and peak memory of one optimiser step.
  - Seconds per epoch, epochs and total training hours of the final runs.

## 7. Expected outcomes

These are hypotheses to be confirmed or rejected by the results. Each is stated with the comparison
that tests it.

1. **Every trained model beats smart persistence at 30–60 min, on every fold.** A model that does not
   is checked for a bug before its results are used.
2. **Regime (ii) beats regime (i) for every model at short horizons (1–15 min)**, because the 1-min
   irradiance carries the fast cloud signal that hourly averages remove. The gap should shrink with
   the horizon, and be largest on ramp samples and highly variable days. On low-variability days the
   regimes should be close.
3. **Native-rate models in regime (iii) at least match their own regime (ii) runs, at a lower cost.**
   They hold the same information with about 4 times fewer observations per window. A gain, if any,
   is expected at 30–60 min, where the slow satellite and reanalysis inputs matter, because those
   are no longer repeated 30–60 times.
4. **Native-rate vs grid models.** Tuned native-rate models matched or beat a tuned iTransformer on
   fold 1 in earlier tuning (validation pinball 0.0102–0.0103 vs 0.0129). We expect HyperIMTS and
   ReIMTS to beat the grid baselines in the same regime, most clearly in the probabilistic scores.
   The RMSE differences may be small (a few MW) and not consistent on all folds. A small or
   inconsistent effect is reported as found.
5. **Errors grow sharply from low to high variability days for every model.** Skill against smart
   persistence should be highest on medium and high variability days, where persistence fails at
   ramps. On low-variability days persistence is hard to beat.
6. **Cost.** Grid models are the cheapest to train in either regime. Native-rate models in regime (ii)
   are the most expensive, since cost grows with the number of observations, and they are cheapest
   in regime (i).

## 8. Limitations

- One plant.
- MERRA-2 is a reanalysis standing in for an operational product, and its grid point is 22.7 km away.
- Satellite latency is assumed to be zero, a best case.
- One seed per run.
- Hyperparameters are tuned on fold 1 only. The grid baselines get a small search (10 trials of 10
  epochs per regime), while the native-rate settings come from a larger search in regime (iii) and are
  reused in (i) and (ii).
- HyperIMTS is used in its reduced form (section 2), so its results are those of that form, not of
  the full model. The settings were most likely searched in the same form: the search's validation
  batches of 256 exceed the memory of the observation self-attention, and its epoch times match the
  reduced form. In the regime (iii) runs, epoch 0 was trained with the self-attention on, before the
  module switched it off at the first validation; all later epochs and every score use the reduced
  form. The full model was also run on all folds and regimes and diverged; those runs are not reported.
- Data cleaning and the fold layout were designed with data from all periods (no model results were
  involved).

## 9. ReIMTS training in regime (iii)

In regime (iii), ReIMTS is trained as in the search that chose its settings (`regime_overrides` in
`configs/reimts.yaml`):

- **temporal-support embedding off**, as in the search;
- **at most 20 epochs** (patience 10), so the warm-up and cosine decay of the learning rate span 20 epochs,
  as in the search trials.

ReIMTS (i) and (ii) keep the support embedding and up to 100 epochs, like the other models.

## 10. Final evaluation on the test blocks

After every setting was fixed (2026-12-03, commit `b8f4c28`), each model × regime × fold of the report is scored once on its fold's test block
(Aug–Dec 2024, Jan–May 2025, Jun–Oct 2025; `09_test.sh`, `scripts/test_eval.py`):

- the saved best checkpoint of each run is loaded with the run's own `config.yaml`; nothing is retrained,
  retuned or reselected, and the test results change no setting;
- before the test block is read, the checkpoint re-predicts its validation block and must reproduce the
  saved validation forecasts (a mismatch stops that run);
- smart persistence is rerun with the test block, with the same per-horizon choice made on validation;
- the scores are those of section 6, on the test blocks (`reports/report_test.md`); the same comparisons
  and the same consistency criterion (same sign in all three folds) apply.

Caveat: the irradiance sensors are suspected of a bias between 2025-10-16 and 2025-11-03 (flagged, not
removed), which overlaps the end of the fold-3 test block.

