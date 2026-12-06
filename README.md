<div align="center">

# Native-Rate Multi-Resolution Forecasting of Utility-Scale PV Power and Ramps

**Multi-resolution, probabilistic, minute-ahead forecasting of a 1640 MWac PV plant**

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![uv](https://img.shields.io/badge/env-uv-DE5FE9)
![Status](https://img.shields.io/badge/status-confidential%20·%20publication%20in%20preparation-B22222)

</div>

> [!CAUTION]
> **Confidential.** This repository is part of a publication in preparation. Do not share, copy or reuse
> its code, results or reports without the authors' permission. The plant data and the trained weights are
> not included; **they can be shared on request to the authors.**

---

## Contents

- [Overview](#overview)
- [Objectives](#objectives)
- [Study design at a glance](#study-design-at-a-glance)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Running the study](#running-the-study)
- [Results and reports](#results-and-reports)
- [Testing](#testing)
- [Reproducibility](#reproducibility)
- [Acknowledgements](#acknowledgements)

---

## Overview

This repository forecasts the AC power of a utility-scale PV plant in the UAE (1640 MWac, single-axis
trackers) **every minute, for each of the next 60 minutes, as three quantiles (10 %, 50 %, 90 %)**.

The inputs arrive at three native rates:

| Rate | Inputs |
|---|---|
| **1 min** | plant power, plane-of-array and global irradiance, temperature, humidity, wind |
| **30 min** | satellite infrared brightness temperature (cloud-top temperature, `GPM_MERGIR`) |
| **60 min** | 23 MERRA-2 aerosol, dust and cloud fields |

Most forecasting models need every input on one common time grid. A comparison between models therefore
usually mixes two choices: **the model** and **how the inputs are put on a grid**. This study separates the
two. It compares strong multivariate grid models with two **native-rate models** that take each
observation at its own time stamp, and it gives every model the same inputs in several forms.

## Objectives

1. **Model family.** Do native-rate models (HyperIMTS, ReIMTS) forecast better than strong multivariate
   grid models (iTransformer, TSMixer, Crossformer)?
   - They are compared with the inputs in the same form for every model (regimes i and ii).
   - The native-rate models are also run on the raw observations (regime iii).
2. **Input regime.** For a fixed model, does the form of the inputs matter?
   - Averaging to 60 min (i) loses the 1-min detail.
   - Forward-filling to 1 min (ii) repeats each slow value up to 60 times.
   - Native rates (iii) keep the observations as they are.
3. **Where the differences appear:** by forecast horizon, on **ramp events**, by **sky condition**, in the
   **calibration** of the quantiles, and against the **computational cost**.

The full design, written before the runs, is in [`docs/study_design.md`](docs/study_design.md).

---

## Study design at a glance

**Models**

| Family | Model | Source | Notes |
|---|---|---|---|
| Reference | **Smart persistence** | `src/models/persistence.py` | k\* held constant; best k\* estimate per horizon on validation |
| Grid | **iTransformer** | PyOmniTS | multivariate; tuned per regime |
| Grid | **TSMixer** | PyOmniTS | multivariate; tuned per regime |
| Grid | **Crossformer** | PyOmniTS | multivariate; tuned per regime |
| Native rate | **HyperIMTS** | PyOmniTS | hypergraph over observations, time stamps and series; temporal-support embedding |
| Native rate | **ReIMTS** (GraFITi backbone) | PyOmniTS | recursive multi-scale sub-spans, scales `[90]`; temporal-support embedding |

The authors' modules are used unchanged. Only the output layer is replaced by a shared **quantile head**
(median + two softplus offsets). Every trained model predicts the **clear-sky index k\*** = power /
clear-sky power, and is scored in **MW against measured power**.

**Input regimes**

| Regime | Name | What the inputs look like | Models |
|---|---|---|---|
| (i) | `coarse60` | every non-power input averaged to clock-aligned 60-min bins | all trained models |
| (ii) | `ffill_1min` | every input forward-filled to the 1-min grid (latest available value) | all trained models |
| (iii) | `native` | every observation at its own rate and time stamp | HyperIMTS, ReIMTS |

The power history always stays at 1 min. An observation enters a forecast only once it is available:
sensors at once, MERRA-2 at the end of its hour, satellite images at their scan time.

**Evaluation**

- **Walk-forward validation**: expanding window, 3 folds, whole days in Gulf time (UTC+4).

  | Fold | Train | Validation | Test |
  |---|---|---|---|
  | fold1 | 2023-05-18 – 2024-04-30 | May–Jul 2024 | Aug–Dec 2024 |
  | fold2 | 2023-05-18 – 2024-09-30 | Oct–Dec 2024 | Jan–May 2025 |
  | fold3 | 2023-05-18 – 2025-02-28 | Mar–May 2025 | Jun–Oct 2025 |

- **Samples**: 120-min input window, 60-min horizon, issue times every daylight minute (sun > 10°).
  Training uses every 5th issue time, with the offset shifted by one minute per epoch.
- **Metrics**: RMSE, MAE, bias, nRMSE, R², pinball loss, CRPS, coverage and skill over smart persistence.
  They are computed per horizon (1, 5, 10, 15, 30, 45, 60 min), on **ramp samples** (P99 of 5- and 15-min
  power changes), and per **day class** (low / medium / high variability).
- **Protocol**:
  - one seed per run;
  - hyperparameters tuned on fold 1 only;
  - every choice made on validation results;
  - the **test blocks read once**, after every setting was fixed.

---

## Repository structure

```
.
├── README.md                     ← this file
├── prepare_data.sh               ← data pipeline: raw files → data/interim/ → data/processed/
├── 00_smoke_test.sh              ← every step with tiny budgets (catches code and memory errors)
├── 01_smart_persistence.sh       ┐
├── 02_itransformer.sh            │
├── 03_tsmixer.sh                 │  one script per model: tuning (grid models) + training
├── 04_crossformer.sh             │  on 3 folds × regimes; resumable, logged to logs/
├── 05_hyperimts.sh               │
├── 06_reimts.sh                  ┘
├── 07_efficiency.sh              ← parameters, FLOPs, latency, throughput, training cost
├── 08_report.sh                  ← validation report: reports/report.md + figures
├── 09_test.sh                    ← final evaluation on the test blocks (run once, last)
│
├── configs/
│   ├── project.yaml              ← horizons, windows, capacity, walk-forward layout, availability
│   ├── plant.yaml                ← plant location and (fitted) tracker geometry
│   ├── sources.yaml              ← how each raw source is read (files, columns, clocks, units)
│   ├── raw_manifest.yaml         ← frozen raw versions and their SHA-256 checksums
│   ├── cleaning.yaml             ← cleaning and curtailment-detection rules
│   ├── split.yaml                ← fold dates (generated)
│   ├── folds/<fold>/             ← per-fold clear-sky model and normalisation (generated)
│   ├── ramp_definition.yaml      ← ramp thresholds (generated, frozen)
│   ├── day_variability.yaml      ← day-variability thresholds from the data pipeline (generated)
│   ├── sky_classes.yaml          ← day-class thresholds used in the evaluation (frozen)
│   ├── regimes.yaml              ← input-regime definitions of the data store
│   ├── regime_labels.yaml        ← regime names used in the reports
│   ├── <model>.yaml              ← per model: settings, regimes, tuning budget, search space
│   └── tuned/<model>_<regime>.yaml ← tuned grid-model settings (written by 02–04)
│
├── src/                          ← shared library
│   ├── data/                     ← sources, cleaning, splits, observation store, samples, fast GPU batches
│   ├── features/                 ← solar geometry, clear-sky power, ramp labels
│   ├── models/                   ← quantile head, grid and native-rate wrappers, smart persistence
│   ├── eval/metrics.py           ← scores in MW, per horizon and subset
│   ├── training.py               ← training loop (AdamW, warm-up + cosine, bf16, early stopping)
│   └── utils/repro.py            ← seeding, git provenance, test-split lock
├── pvcompare/                    ← study code
│   ├── runner.py                 ← tuning + final runs, resumable
│   ├── models.py                 ← TSMixer and Crossformer with the quantile head
│   ├── sky.py                    ← day classes and per-class scores
│   └── selection.py              ← which runs the reports compare
├── scripts/
│   ├── data/                     ← freeze_raw, clean, make_split, targets, samples, make_synthetic
│   ├── run_model.py, smart_persistence.py, smart_persistence_fold.py
│   ├── efficiency.py, report.py, test_eval.py, val_test_figures.py
│   └── common.sh                 ← logging helper for the shell entry points
├── tests/                        ← unit and data tests (pytest)
├── external/PyOmniTS/            ← model implementations (git submodule, v2.0.2)
│
├── data/                         ← not in git · see data/README.md
├── results/                      ← run records (scores, configs, curves) · see results/README.md
├── reports/                      ← technical report, validation and test reports, figures
├── docs/study_design.md          ← objectives, methods, expected outcomes
└── logs/                         ← one log per script call (not in git)
```

---

## Installation

**Requirements**

- Linux with an NVIDIA GPU with **16 GB** of memory. The study used an RTX 4090 Laptop GPU. The tests and
  the data pipeline also run on CPU.
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 and every package from `uv.lock`).
- `git`, and `tmux` for the long runs (recommended).

**Steps**

```bash
git clone --recurse-submodules <repository-url> pv-native-rate
cd pv-native-rate
make setup              # = git submodule update --init --recursive && uv sync
make test               # = uv run pytest -q   (runs on a synthetic sample; no plant data needed)
```

`make setup` fetches PyOmniTS at the pinned commit (`external/PyOmniTS`, v2.0.2) and creates `.venv/`. It
installs PyTorch 2.9.1 with CUDA, NumPy, pandas, pvlib, TensorBoard and the PyOmniTS dependencies. Every
command below runs through `uv run`, so the environment never has to be activated by hand.

---

## Data

> [!IMPORTANT]
> **No data is included, from any stage of the processing pipeline** (raw, cleaned or processed). Build the
> dataset yourself with the step-by-step guide in
> [`data/README.md`](data/README.md#0-constructing-the-dataset-step-by-step): what to collect, from which
> source, in which format, and how to register, check and process it.

| Source | Content | Rate | Availability |
|---|---|---|---|
| Plant SCADA + weather station | power, POA and GHI irradiance, weather | 1 min | plant operator · **on request to the authors** |
| MERRA-2 `M2T1NXAER` v5.12.4 | aerosol and dust fields | 60 min | public (NASA GES DISC) |
| MERRA-2 `M2T1NXRAD` v5.12.4 | cloud fraction and optical thickness | 60 min | public (NASA GES DISC) |
| `GPM_MERGIR` v1 | infrared brightness temperature | 30 min | public (NASA GES DISC) |

Once the raw files are in `data/raw/`, one command builds everything the models need (a few minutes on
CPU):

```bash
bash prepare_data.sh    # verify → check → clean → folds → clear-sky model, k*, ramps → sample indices
```

---

## Running the study

Run the scripts **from the repository root, in order**, ideally inside `tmux`. Each script logs to
`logs/<script>_<date-time>.log` and **can be resumed**: run the same command again after a crash.

| Step | Command | What it does | Time* |
|:-:|---|---|---:|
| 0 | `bash prepare_data.sh` | data pipeline ([Data](#data)) | ~2 min |
| 1 | `bash 00_smoke_test.sh` | every step below with tiny budgets (fold 1, 1 epoch, 20 batches) | ~20 min |
| 2 | `bash 01_smart_persistence.sh` | smart persistence, 3 folds (CPU) | ~1 min |
| 3 | `bash 02_itransformer.sh` | tuning on fold 1 for (i) and (ii), 10 trials × 10 epochs each; then 3 folds × 2 regimes | ~0.9 h |
| 4 | `bash 03_tsmixer.sh` | the same for TSMixer | ~0.9 h |
| 5 | `bash 04_crossformer.sh` | the same for Crossformer | ~10 h |
| 6 | `bash 05_hyperimts.sh` | 3 folds × regimes (i), (ii), (iii) | ~25 h |
| 7 | `bash 06_reimts.sh` | 3 folds × regimes (i), (ii), (iii) | ~47 h |
| 8 | `bash 07_efficiency.sh` | efficiency profile of every model × regime | ~10 min |
| 9 | `bash 08_report.sh` | validation report `reports/report.md` + `reports/figures/` | ~10 min |
| 10 | `bash 09_test.sh` | **final test**: every compared run's best checkpoint on its test block; `reports/report_test.md` | ~1.2 h |
| 11 | `uv run python scripts/val_test_figures.py` | validation-vs-test figures of the technical report | <1 min |

<sub>* Measured on an RTX 4090 Laptop GPU (16 GB). About 100 GPU-hours in total. Steps 2–7 are independent
but share the GPU, so run them one at a time.</sub>

> [!WARNING]
> **Run `09_test.sh` only once every setting is final.** It is the only script that reads the test blocks
> (`--final-test`). Every other loader refuses to read them (`src/utils/repro.py`).

**Options** (any model script):

```bash
bash 05_hyperimts.sh --regimes native       # one regime
bash 05_hyperimts.sh --folds fold2          # one fold
bash 05_hyperimts.sh --smoke                # this model's smoke test only
```

**Resuming and failures.**

- Finished tuning trials and finished runs are skipped.
- An unfinished run folder is moved to `_incomplete/` and that run restarts from epoch 0.
- A failed run does not stop the others. The script lists the failures at the end and exits with status 1.
  A rerun retries only the failed runs.

**GPU memory.** The largest settings are HyperIMTS in regime (ii) (~12.6 GB) and ReIMTS in regime (ii)
(~7.2 GB, at 16 × 2 accumulated samples). Close other GPU programs while they run.

**Monitoring.** `make tb` opens TensorBoard on `results/`.

---

## Results and reports

| Path | Contents |
|---|---|
| [`reports/technical_report.md`](reports/technical_report.md) | the write-up: data, methods, settings, validation and test results, findings, limitations, reproduction |
| [`reports/report.md`](reports/report.md) | every validation score per model × regime × fold × horizon × subset (generated) |
| [`reports/report_test.md`](reports/report_test.md) | the same on the test blocks (generated) |
| `reports/figures/` | skill and RMSE by horizon, ramps, day classes, calibration, efficiency, forecast examples |
| [`results/`](results/README.md) | the record of every run: configs, training curves, timings, score tables (no weights) |

> [!NOTE]
> The results are **confidential and unpublished**; see [`results/README.md`](results/README.md).

---

## Testing

```bash
uv run pytest -q                         # all tests
uv run pytest -q tests/test_study.py     # study code only
```

- **Code tests** run anywhere, on a synthetic 14-day sample that `tests/conftest.py` builds with
  `scripts/data/make_synthetic.py`. They cover the loaders, fast batches, quantile head, model wrappers,
  gradient accumulation, metrics and the test-split lock.
- **Data tests** check the cleaned series, targets and sample indices. They are skipped until
  `prepare_data.sh` has run.

---

## Reproducibility

- **Pinned environment**: `uv.lock`, plus the PyOmniTS submodule at a fixed commit.
- **Frozen raw data**: checksums in `configs/raw_manifest.yaml`, checked by `freeze_raw.py --verify`.
- **Seeded, deterministic runs**: seed 0 and deterministic cuDNN. bfloat16 autocast: float16 overflows in
  the PyOmniTS attention.
- **Provenance**: every run writes its `config.yaml` and `git.json` (repository and PyOmniTS commits, plus
  a dirty flag).
- **Fixed definitions**: fold dates, ramp thresholds and day-class thresholds are generated once and frozen.
- **Test-block lock**: the test split is readable only with `--final-test`.

**Known limitations** (technical report, §12):

- one plant, and one seed per run;
- MERRA-2 is a reanalysis that stands in for an operational product, and its grid point is 22.7 km from
  the plant;
- the satellite latency is assumed to be 0;
- the cleaning rules and the fold layout were designed with data from all periods (but no model results).

---

## Acknowledgements

- Model implementations from **[PyOmniTS](https://github.com/Ladbaby/PyOmniTS)** (MIT License): HyperIMTS,
  ReIMTS, GraFITi, iTransformer, TSMixer, Crossformer.
- MERRA-2 reanalysis (NASA GMAO) and the NCEP/CPC merged IR product (`GPM_MERGIR`), distributed by the
  NASA Goddard Earth Sciences Data and Information Services Center (GES DISC).

<div align="center">
<sub>© The authors. All rights reserved. Confidential: publication in preparation.</sub>
</div>
