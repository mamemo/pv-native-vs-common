# 📊 Results

> [!CAUTION]
> **Confidential: part of a publication in preparation.** The results in this folder are unpublished.
> Do not copy, share, cite or reuse them until the publication is out, unless the authors agree.
>
> **Model weights, saved forecasts and the plant data are not included.** They can be shared on request to
> the authors.

This folder holds the record of every run in the study: the exact settings, training curves, timings and
scores, as CSV, YAML and JSON. The figures and tables built from these files are in
[`../reports/`](../reports/):

- `technical_report.md`: the write-up.
- `report.md`: validation scores.
- `report_test.md`: test scores.

---

## Contents

1. [At a glance](#1-at-a-glance)
2. [Folder layout](#2-folder-layout)
3. [Run naming](#3-run-naming)
4. [Files in a run](#4-files-in-a-run)
5. [Score tables](#5-score-tables)
6. [Tuning, efficiency and test records](#6-tuning-efficiency-and-test-records)
7. [What is not included](#7-what-is-not-included)
8. [Working with the results](#8-working-with-the-results)

---

## 1. At a glance

| Folder | What | Runs |
|---|---|---:|
| `runs/` | final runs: each model × regime × fold, scored on validation | 39 |
| `tuning/` | random search of the grid models on fold 1: 10 trials per model × regime | 60 |
| `test/` | the final evaluation: every compared run scored once on its fold's test block | 39 |
| `efficiency/` | parameters, FLOPs, latency, throughput, training time and memory per model × regime | — |

**Models.** `smart_persistence` (reference), `itransformer`, `tsmixer`, `crossformer` (grid models),
`hyperimts`, `reimts` (native-rate models).

**Regimes.**

| Name | Label | Inputs |
|---|---|---|
| `coarse60` | (i) common 60 min | every non-power input averaged to 60-min bins |
| `ffill_1min` | (ii) common 1 min | every input forward-filled to the 1-min grid |
| `native` | (iii) native rates | every observation at its own rate and time stamp (HyperIMTS, ReIMTS only) |
| `all` | — | smart persistence, which reads only the power history |

**Folds.** `fold1`, `fold2`, `fold3`: walk-forward, expanding window. The validation blocks are
May–Jul 2024, Oct–Dec 2024 and Mar–May 2025. The test blocks are Aug–Dec 2024, Jan–May 2025 and
Jun–Oct 2025 ([`../data/README.md`](../data/README.md#7-conventions-and-decisions)). One seed (0) per run.

---

## 2. Folder layout

```
results/
├── README.md                                    ← this file
├── runs/<model>/<regime>/<run>/                 ← final runs (validation)
│   └── smart_persistence/all/<run>/
├── tuning/<model>/<regime>/
│   ├── trials.csv                               ← one row per trial
│   └── <run>/                                   ← one folder per trial attempt (fold 1, ≤ 10 epochs)
├── test/
│   ├── FINAL_TEST.md                            ← when and at which commit the test blocks were read
│   ├── val_check.csv                            ← per run: validation re-check and test RMSE
│   └── <model>/<regime>/<run>/                  ← test scores of each compared run
└── efficiency/efficiency.csv
```

---

## 3. Run naming

```
<YYYYMMDD-HHMMSS>_<model>_<regime>_tune_t<NN>_<fold>_s<seed>
20261129-233300_reimts_native_tune_t01_fold1_s0
20261120-090912_crossformer_coarse60_tune_t00_fold1_s0
```

The time stamp is the start of the run (Gulf time). A test folder keeps the name of the run it evaluates,
so `test/<model>/<regime>/<run>` and `runs/<model>/<regime>/<run>` describe the same
model.

---

## 4. Files in a run

| File | In | Contents |
|---|---|---|
| `config.yaml` | all | the exact configuration of the run: model, data, training, fold, seed |
| `git.json` | runs, tuning | `commit`: commit of the development repository; `dirty`: uncommitted changes to tracked files; `pyomnits_commit`: PyOmniTS commit (v2.0.2) |
| `metrics.csv` | trained models | per epoch: `epoch`, `train_loss`, `val_loss` (pinball loss on k\*), `lr`, `seconds` |
| `summary.json` | all | `best_epoch`, `best_val_loss`, `epochs_run`, `stop_reason` (`early_stop` / `max_epochs`), `seconds`, `seconds_per_epoch`, `peak_gpu_mem_mb`, `device`, `mixed_precision`, `n_params`, `series` (input series), `n_train_issue_times`, `val_rmse_mw_all`, `val_pinball_kstar_all`, `run_dir` |
| `scores_val.csv` | runs, tuning | validation scores per horizon and subset ([§5](#5-score-tables)) |
| `scores_val_sky.csv` | runs | the same per day class: low, medium, high variability |
| `scores_test.csv`, `scores_test_sky.csv` | test | the same on the test block |
| `persistence.yaml` | smart persistence | per horizon: the chosen k\* estimate (last value, 5- or 15-min mean) and the quantile offsets |
| `NOTE.md` | 6 HyperIMTS runs | a note on the run (the observation self-attention switched itself off after epoch 0) |

Training settings shared by every trained model: AdamW (lr 1e-3, weight decay 0.01), linear warm-up then
cosine decay, bfloat16 mixed precision, early stopping on the validation pinball loss (patience 10,
at most 100 epochs, unless `config.yaml` says otherwise), and the best checkpoint kept.

---

## 5. Score tables

`scores_val.csv` and `scores_test.csv` have one row per **horizon** × **subset**:

| Column | Meaning |
|---|---|
| `horizon` | minutes ahead: 1, 5, 10, 15, 30, 45, 60, and `all` (every horizon 1–60 pooled) |
| `subset` | `all` (every sample), `ramp_P99_w5`, `ramp_P99_w15`: samples with a ramp in their 60-min target window, i.e. a 5- or 15-min power change at or above the 99th percentile of fold-1 training daylight (`configs/ramp_definition.yaml`) |
| `n_samples`, `n` | issue times in the subset; scored (issue time, horizon) pairs (sun > 10°, not excluded) |
| `rmse_mw`, `mae_mw`, `bias_mw` | point errors of the median forecast, MW, against **measured** power |
| `nrmse_pct`, `wmape_pct`, `marre_pct` | RMSE / 1640 MW; Σ\|error\| / Σ\|power\|; mean \|error\| / (max − min measured power of the scored set), all in % |
| `r2` | coefficient of determination |
| `pinball_mw`, `crps_mw` | mean pinball loss of the 10/50/90 % quantiles (MW), and CRPS approximated from them as 2 × pinball (MW) |
| `coverage_pct` | share of observations inside the 10–90 % band (target 80 %) |
| `below_q10_pct`, `below_q50_pct`, `below_q90_pct` | share below each quantile (targets 10, 50, 90 %) |
| `pinball_kstar` | pinball loss on the clear-sky index k\* (the training loss) |

The `*_sky.csv` files add `sky` (the day class) and `n_days` in front of the same columns.

**Skill** in the reports is `1 − RMSE_model / RMSE_smart_persistence` on the same fold, subset and
horizon. **Pooled** values are the mean ± standard deviation over the three folds. A difference is called
**consistent** when it has the same sign in every fold.

---

## 6. Tuning, efficiency and test records

**`tuning/<model>/<regime>/trials.csv`**: one row per trial.

- `trial`: trial 0 is the authors' default setting.
- `params`, plus one column per searched setting.
- `val_loss`: the best validation pinball loss on k\*, used to rank the trials.
- `val_rmse_mw_all`, `best_epoch`, `seconds`, `stop_reason`, `n_params`, `peak_gpu_mem_mb`, `run_dir`.
- `error`: set when the trial failed, for example out of memory.

The best trial's setting is in `../configs/tuned/<model>_<regime>.yaml`. HyperIMTS and ReIMTS were not
retuned (technical report, §5.2).

**`efficiency/efficiency.csv`**: one row per model × regime.

- `n_params`, `gflops_per_sample`.
- `latency_ms_1`: latency for one sample.
- `throughput_per_s`.
- `train_ms_per_step`, `train_peak_mb`.
- `s_per_epoch_mean`, `epochs_run_mean`, `train_hours_total`: over the 3 folds.
- `run_peak_mb`.
- `obs_per_window`: input observations per forecast.
- `cpu_seconds_per_fold`: smart persistence only.

**`test/val_check.csv`**: one row per evaluated run.

- `val_rmse_saved` and `val_rmse_repredicted`: the restored checkpoint must re-predict its validation block
  exactly (`val_check`, `val_max_abs_diff_kstar`) before its test block is scored.
- `test_rmse_mw_all`, `test_pinball_kstar_all`, `n_test_issue_times`, `seconds`.

**`test/FINAL_TEST.md`** records that the test blocks were read once (2026-12-03), after every setting
had been fixed. No test result changed a setting.

---

## 7. What is not included

| Left out | Where it is written | Why |
|---|---|---|
| `best.pt`: model weights | every trained run | size (~2 GB) and confidentiality; **shared on request** |
| `forecasts_val.npz`, `forecasts_test.npz`: k\* quantiles for every issue time | every run | together with the clear-sky model they reproduce the plant's power series; **shared on request** |
| `tb/`: TensorBoard event files | trained runs | duplicate `metrics.csv` |
| `_smoke/`, `_incomplete/` | smoke tests, interrupted runs | not results |

A tuning folder without `summary.json` is an attempt that was interrupted and then rerun; `trials.csv`
lists every finished (or failed) trial once.

Paths inside the files (`run_dir`) are relative to the repository root.

---

## 8. Working with the results

Read any score table directly:

```python
import pandas as pd
from pathlib import Path

rows = []
for f in Path("results/test").glob("*/*/*/scores_test.csv"):
    model, regime, run = f.parts[-4:-1]
    s = pd.read_csv(f).query("horizon == 'all' and subset == 'all'")
    rows.append({"model": model, "regime": regime, "fold": run.split("_")[-2], "rmse_mw": s.rmse_mw.item()})
print(pd.DataFrame(rows).pivot_table(index=["model", "regime"], columns="fold", values="rmse_mw").round(1))
```

**Regenerating the reports.** `08_report.sh`, `09_test.sh` and `scripts/val_test_figures.py` also read the
saved forecasts and checkpoints, so they need the files of §7. Training the models again with the scripts
writes them in the same layout.

**Adding runs.** New runs land in this layout. A model × regime with finished runs is skipped, so move or
delete the folder of a run to train it again.
