# 📂 Data

> [!IMPORTANT]
> **No data is distributed with this repository, from any stage of the processing pipeline.** The plant
> measurements are confidential. The repository therefore contains no raw files, no cleaned series
> (`data/interim/`), no targets or sample indices (`data/processed/`) and no pipeline reports
> (`reports/data/`), in any format (CSV, Parquet or other). Only empty folders are kept, and
> [`.gitignore`](../.gitignore) keeps everything under `data/` out of git. You build the dataset yourself by
> following [section 0](#0-constructing-the-dataset-step-by-step). **The data used in the study can be
> shared on request to the authors.**

---

## Contents

0. [Constructing the dataset, step by step](#0-constructing-the-dataset-step-by-step)
1. [Overview](#1-overview)
2. [Folder layout](#2-folder-layout)
3. [Sources to collect](#3-sources-to-collect)
   - [3.1 Plant SCADA and weather station](#31-plant-scada-and-weather-station-sensor)
   - [3.2 MERRA-2 aerosol and dust](#32-merra-2-aerosol-and-dust-merra2_aerosol)
   - [3.3 MERRA-2 cloud](#33-merra-2-cloud-merra2_cloud)
   - [3.4 Satellite infrared brightness temperature](#34-satellite-infrared-brightness-temperature-irbt)
4. [Registering the files](#4-registering-the-files-freeze-and-verify)
5. [Building the processed data](#5-building-the-processed-data)
6. [What the pipeline produces](#6-what-the-pipeline-produces)
7. [Conventions and decisions](#7-conventions-and-decisions)
8. [Synthetic sample for the tests](#8-synthetic-sample-for-the-tests)

---

## 0. Constructing the dataset, step by step

Follow these steps once, from the repository root, after the [installation](../README.md#installation).
Sections 1–7 give the details of each step.

**Step 1: Collect the four sources** ([section 3](#3-sources-to-collect)). Each needs to cover at least
2023-05-18 to 2025-12-01 (Gulf time).

| Source | Where from | Files to produce |
|---|---|---|
| Plant SCADA + weather station | the plant operator (or the authors, on request) | `PV_plant_dataset.csv` |
| MERRA-2 `M2T1NXAER` v5.12.4 | NASA GES DISC (free Earthdata login) | `merra_aer_fields_timeseries.csv`, `merra_dust_fields_timeseries.csv`, `merra_variable_metadata.csv` |
| MERRA-2 `M2T1NXRAD` v5.12.4 | NASA GES DISC | `merra_cloud_fields_timeseries.csv` |
| `GPM_MERGIR` v1 | NASA GES DISC | `merra_irbt_timeseries.csv` (2023–2024) and `irbt_timeseries.csv` (2025), or one file for all years |

**Step 2: Write each file in the expected format** ([section 3](#3-sources-to-collect)):

- the column names and time formats of the tables in section 3;
- UTC for the satellite and reanalysis files, Gulf time for the plant file;
- the nearest grid point or pixel to the plant;
- no interpolation, resampling or unit conversion;
- missing values left blank.

**Step 3: Register the files** ([section 4](#4-registering-the-files-freeze-and-verify)). This copies them
into `data/raw/<source>/v1/`, makes them read-only and records their checksums:

```bash
mv configs/raw_manifest.yaml configs/raw_manifest.study.yaml     # the study's checksums, for comparison
uv run python scripts/data/freeze_raw.py --source sensor         --version v1 --note "plant SCADA" <files>
uv run python scripts/data/freeze_raw.py --source merra2_aerosol --version v1 --note "M2T1NXAER"   <files>
uv run python scripts/data/freeze_raw.py --source merra2_cloud   --version v1 --note "M2T1NXRAD"   <files>
uv run python scripts/data/freeze_raw.py --source irbt           --version v1 --note "GPM_MERGIR"  <files>
```

(With the study's own files, shared on request, skip the `mv`: copy them into the layout of
[section 2](#2-folder-layout) and the shipped manifest verifies them.)

**Step 4: Check the sources as the pipeline reads them:**

```bash
uv run python scripts/data/check_sources.py
```

With the study's data, the output is:

```
sensor        1,336,321 rows  2023-05-18 00:00 .. 2025-12-01 00:00 (Gulf time)  step 1 min   7 variables  0 missing values
merra2_aer       26,304 rows  2023-01-01 04:30 .. 2026-01-01 03:30 (Gulf time)  step 60 min  16 variables  0 missing values
merra2_dust      26,304 rows  2023-01-01 04:30 .. 2026-01-01 03:30 (Gulf time)  step 60 min   5 variables  0 missing values
merra2_cloud     26,304 rows  2023-01-01 04:30 .. 2026-01-01 03:30 (Gulf time)  step 60 min   2 variables  0 missing values
irbt             52,608 rows  2023-01-01 04:00 .. 2026-01-01 03:30 (Gulf time)  step 30 min   1 variables  53 missing values
```

Your output should show the same time steps and variable counts, a period that covers the plant series,
and no error. A wrong time format or column name fails here, before any processing.

**Step 5: Build the dataset** ([section 5](#5-building-the-processed-data)). This takes a few minutes on CPU:

```bash
bash prepare_data.sh        # verify → check → clean → folds → targets → samples
```

**Step 6: Check the result:**

```bash
uv run pytest -q            # the data tests run now that data/interim/ and data/processed/ exist
git status --short data/    # must print nothing: no data file is ever tracked
```

If you use new data, also copy the two day-variability thresholds into `configs/sky_classes.yaml`
([section 5](#5-building-the-processed-data)). The dataset is then ready for `00_smoke_test.sh` and the
model scripts.

---

## 1. Overview

The study forecasts the AC power of one utility-scale PV plant in the UAE (1640 MWac, single-axis
trackers, bifacial modules; latitude 24.128761° N, longitude 54.548256° E, altitude 37 m). The inputs come
from four sources at three native rates:

| Source folder | What it holds | Native rate | Time stamps in file | Provider | Public |
|---|---|---|---|---|:---:|
| `sensor` | AC power, plane-of-array and global irradiance, weather | 1 min | Gulf time (UTC+4), instant | plant operator | ❌ |
| `merra2_aerosol` | 21 aerosol and dust fields | 60 min (hourly mean) | UTC, mid-interval | NASA GES DISC, MERRA-2 `M2T1NXAER` | ✅ |
| `merra2_cloud` | total cloud fraction, cloud optical thickness | 60 min (hourly mean) | UTC, mid-interval | NASA GES DISC, MERRA-2 `M2T1NXRAD` | ✅ |
| `irbt` | infrared brightness temperature (cloud-top temperature) | 30 min (instant image) | UTC, instant | NASA GES DISC, `GPM_MERGIR` | ✅ |

**Period:** the plant series runs from **2023-05-18 00:00 to 2025-12-01 00:00 (Gulf time)**. The satellite
and reanalysis series must cover at least the same period. The study's files cover the whole calendar
years 2023–2025 in UTC.

How each source is read (file names, time columns, formats, time zones, units) is set in
[`configs/sources.yaml`](../configs/sources.yaml). Provide files that match it as described below, or edit
that file to match your files.

---

## 2. Folder layout

Each source is stored as a **frozen version** in `data/raw/<source>/<version>/`. The version the pipeline
reads is the `active` one in [`configs/raw_manifest.yaml`](../configs/raw_manifest.yaml).

```
data/
├── README.md                                   ← this file
├── raw/                                        ← collected files, read-only once frozen (not in git)
│   ├── sensor/v1/
│   │   └── PV_plant_dataset.csv
│   ├── merra2_aerosol/v1/
│   │   ├── merra_aer_fields_timeseries.csv
│   │   ├── merra_dust_fields_timeseries.csv
│   │   └── merra_variable_metadata.csv
│   ├── merra2_cloud/v1/
│   │   └── merra_cloud_fields_timeseries.csv
│   └── irbt/v1/
│       ├── merra_irbt_timeseries.csv           ← 2023–2024
│       └── irbt_timeseries.csv                 ← 2025
├── interim/                                    ← cleaned series, one Parquet per variable (generated)
├── processed/                                  ← targets, ramp labels, day classes, sample indices (generated)
└── sample/                                     ← synthetic sample for the tests (generated)
```

Only the files listed above are **required**. The study's frozen versions also hold extraction metadata
(JSON, coverage CSVs), which the pipeline does not read.

---

## 3. Sources to collect

Every CSV is comma-separated, UTF-8 (a byte-order mark is accepted), with a header row. Leave missing
values blank. Do not interpolate, resample or convert units: cleaning and resampling are done by the
pipeline.

### 3.1 Plant SCADA and weather station (`sensor`)

**Source:** the plant operator (SCADA export of the plant total and the on-site weather station). This data
is **not public**. The file used in the study can be shared on request to the authors.

**File:** `data/raw/sensor/v1/PV_plant_dataset.csv`. One row per minute, no duplicated time
stamps.

| Column | Unit | Description |
|---|---|---|
| `timestamp` | — | `YYYY-MM-DD HH:MM:SS`, **Gulf Standard Time (Asia/Dubai, UTC+4)**, the reading at that instant |
| `active_power` | MW | gross AC active power, sum of all inverters (**the forecast target**) |
| `poa_irrad` | W/m² | plane-of-array irradiance (tracker-mounted sensor) |
| `ghi` | W/m² | global horizontal irradiance |
| `temperature` | °C | ambient air temperature |
| `humidity` | % | relative humidity |
| `wind_speed` | m/s | wind speed |
| `wind_direction` | ° | wind direction (0–360, clockwise from north) |

```csv
timestamp,active_power,ghi,humidity,poa_irrad,temperature,wind_direction,wind_speed
2023-05-18 00:00:00,0.0,0.0,49.232715,0.0,27.576306,149.815039,2.604978
```

> [!NOTE]
> For another plant, set its coordinates, capacity and tracker geometry in
> [`configs/plant.yaml`](../configs/plant.yaml) and [`configs/project.yaml`](../configs/project.yaml)
> (`capacity_mw`), and check the curtailment rules in [`configs/cleaning.yaml`](../configs/cleaning.yaml).

### 3.2 MERRA-2 aerosol and dust (`merra2_aerosol`)

**Source:** NASA GMAO MERRA-2 reanalysis, collection **`M2T1NXAER` v5.12.4** (*tavg1_2d_aer_Nx*: hourly
time-averaged 2-D aerosol diagnostics), DOI [10.5067/KLICLTZ8EM9D](https://doi.org/10.5067/KLICLTZ8EM9D),
distributed by the [NASA GES DISC](https://disc.gsfc.nasa.gov/) (free
[Earthdata login](https://urs.earthdata.nasa.gov/) required).

**Extraction:** the **nearest native grid point** to the plant, **24.0° N, 54.375° E** (0.5° × 0.625° grid,
about 22.7 km from the plant). Keep every hourly value as published: no unit conversion, interpolation, gap
filling or resampling. The study's values were written with 17 significant digits.

**Time stamps:** UTC, ISO 8601, at the **midpoint** of each hourly averaging interval (`…T00:30:00Z` stands
for 00:00–01:00 UTC). The pipeline makes each value available at the end of its hour.

**Files** (one column per variable, after `Timestamp_UTC`):

| File | Variables |
|---|---|
| `merra_aer_fields_timeseries.csv` | `BCFLUXU`, `BCFLUXV`, `OCFLUXU`, `OCFLUXV`, `SSFLUXU`, `SSFLUXV`, `SUFLUXU`, `SUFLUXV` (column mass fluxes, kg m⁻¹ s⁻¹); `SO4SMASS`, `SSSMASS`, `OCSMASS`, `BCSMASS` (surface mass concentrations, kg m⁻³); `SSEXTTAU`, `BCEXTTAU`, `SUEXTTAU`, `OCEXTTAU` (extinction AOT at 550 nm, 1) |
| `merra_dust_fields_timeseries.csv` | `DUEXTTAU` (dust extinction AOT at 550 nm), `DUFLUXU`, `DUFLUXV` (dust column mass fluxes), `DUSMASS` (dust surface mass concentration), `TOTEXTTAU` (total aerosol extinction AOT at 550 nm) |
| `merra_variable_metadata.csv` | one row per variable: `variable,description,units,output_file`. The pipeline reads the variable list, units and descriptions from it. |

```csv
Timestamp_UTC,BCFLUXU,BCFLUXV,OCFLUXU,...,OCEXTTAU
2023-01-01T00:30:00Z,9.5397808763664216e-06,-1.9966087165812496e-06,4.6400720748351887e-05,...,0.016509668901562691

variable,description,units,output_file
BCFLUXU,Black carbon column u-wind mass flux,kg m-1 s-1,merra_aer_fields_timeseries.csv
DUEXTTAU,Dust extinction AOT at 550 nm,1,merra_dust_fields_timeseries.csv
```

### 3.3 MERRA-2 cloud (`merra2_cloud`)

**Source:** MERRA-2 collection **`M2T1NXRAD` v5.12.4** (*tavg1_2d_rad_Nx*: hourly radiation diagnostics),
DOI [10.5067/Q9QMY5PBNV1T](https://doi.org/10.5067/Q9QMY5PBNV1T), from the NASA GES DISC.

**Extraction:** the same grid point (24.0° N, 54.375° E), with the same rules and time stamps as in 3.2.

**File:** `merra_cloud_fields_timeseries.csv`

| Column | Unit | Description |
|---|---|---|
| `Timestamp_UTC` | — | ISO 8601, UTC, midpoint of the hourly averaging interval |
| `CLDTOT` | 1 | total cloud area fraction (0–1, not percent) |
| `TAUTOT` | 1 | in-cloud optical thickness of all clouds |
| `grid_latitude`, `grid_longitude`, `distance_km` | — | *optional:* grid point used and its distance to the plant (not read) |

```csv
Timestamp_UTC,CLDTOT,TAUTOT,grid_latitude,grid_longitude,distance_km
2023-01-01T00:30:00Z,0.0064315800555050373,0.10821555554866791,24,54.375,22.681061587706598
```

### 3.4 Satellite infrared brightness temperature (`irbt`)

**Source:** NCEP/CPC merged geostationary infrared, **`GPM_MERGIR` v1** (*NCEP/CPC L3 Half Hourly 4 km
Global (60S–60N) Merged IR*), DOI [10.5067/P4HZB9N27EKU](https://doi.org/10.5067/P4HZB9N27EKU), from the
NASA GES DISC.

**Extraction:** the **pixel nearest the plant** (great-circle distance between pixel centres). For 2025 this
is the pixel centred at 24.1419° N, 54.5493° E, 1.47 km from the plant. Keep both half-hourly images per
hour, in kelvin, without regridding, interpolation or gap filling.

**Time stamps:** UTC, the nominal scan time (`:00` and `:30`). The pipeline makes an image available at its
scan time (zero latency, a best case stated in the report).

The study's series comes from two extractions, joined at 2025-01-01 00:00 UTC (their distributions match
across the join). [`configs/sources.yaml`](../configs/sources.yaml) reads them as two `parts`:

| File | Period (UTC) | Columns | Time format |
|---|---|---|---|
| `merra_irbt_timeseries.csv` | 2023-01-01 – 2024-12-31 | `Time_UTC`, `IRBT_at_station_K` | `M/D/YYYY H:MM`, e.g. `1/1/2023 0:30` |
| `irbt_timeseries.csv` | 2025-01-01 – 2025-12-31 | `Timestamp_UTC`, `IRBT_K` (`IRBT_C`, `grid_latitude`, `grid_longitude`, `distance_km` optional) | ISO 8601, e.g. `2025-01-01T00:30:00Z` |

```csv
Time_UTC,IRBT_at_station_K
1/1/2023 0:00,285

Timestamp_UTC,IRBT_K,IRBT_C,grid_latitude,grid_longitude,distance_km
2025-01-01T00:00:00Z,255,-18.149999999999977,24.141902923583984,54.54931640625,1.4652736244120101
```

> [!TIP]
> **One extraction for the whole period** is simpler: write a single `irbt_timeseries.csv` (columns
> `Timestamp_UTC,IRBT_K`, 2023–2025) and keep only its entry under `irbt: parts:` in
> `configs/sources.yaml`. The two parts must not overlap in time.

<details>
<summary><b>Example: extracting a grid-point series with <code>xarray</code></b></summary>

Download the granules for 2023–2025 from the GES DISC (web subsetter, OPeNDAP, `earthaccess` or
`harmony-py`; spatial subsetting around the plant keeps the downloads small), then select the nearest
grid point and write the CSV. A sketch for the MERRA-2 cloud fields:

```python
import xarray as xr

ds = xr.open_mfdataset("MERRA2_*.tavg1_2d_rad_Nx.*.nc4", combine="by_coords")
pt = ds[["CLDTOT", "TAUTOT"]].sel(lat=24.128761, lon=54.548256, method="nearest")
df = pt.to_dataframe()[["CLDTOT", "TAUTOT"]]
df.index = df.index.strftime("%Y-%m-%dT%H:%M:%SZ")        # MERRA-2 times are the interval midpoints (:30)
df.rename_axis("Timestamp_UTC").to_csv("merra_cloud_fields_timeseries.csv", float_format="%.17g")
```

Do the same with `M2T1NXAER` (the 21 variables of 3.2, split into the two files) and with `GPM_MERGIR`
(variable `Tb`, which becomes `IRBT_K`; `lat`/`lon` select the nearest pixel). Check the result: one row per
hour (MERRA-2) or per half hour (IRBT), in UTC, and no duplicated time stamps.
</details>

---

## 4. Registering the files: freeze and verify

The pipeline reads only frozen versions. `scripts/data/freeze_raw.py` copies files into
`data/raw/<source>/<version>/`, makes them read-only, and records their SHA-256 checksums in
`configs/raw_manifest.yaml`.

**A. With the study's files (shared on request).** Put them in the layout of section 2 and verify them.
Every file must report `ok`:

```bash
uv run python scripts/data/freeze_raw.py --verify
```

**B. With data you compiled yourself.** The shipped manifest lists the study's files, which your copies will
not match. Start from an empty manifest and freeze each source as `v1`:

```bash
mv configs/raw_manifest.yaml configs/raw_manifest.study.yaml        # keep the study's checksums for reference
uv run python scripts/data/freeze_raw.py --source sensor         --version v1 --note "plant SCADA export" \
    /path/to/PV_plant_dataset.csv
uv run python scripts/data/freeze_raw.py --source merra2_aerosol --version v1 --note "M2T1NXAER v5.12.4" \
    /path/to/merra_aer_fields_timeseries.csv /path/to/merra_dust_fields_timeseries.csv \
    /path/to/merra_variable_metadata.csv
uv run python scripts/data/freeze_raw.py --source merra2_cloud   --version v1 --note "M2T1NXRAD v5.12.4" \
    /path/to/merra_cloud_fields_timeseries.csv
uv run python scripts/data/freeze_raw.py --source irbt           --version v1 --note "GPM_MERGIR v1" \
    /path/to/merra_irbt_timeseries.csv /path/to/irbt_timeseries.csv
uv run python scripts/data/freeze_raw.py --verify
```

> [!TIP]
> MERRA-2 and GPM_MERGIR are public and versioned. An extraction that follows section 3 exactly should give
> the same values as the study's. Compare your checksums with `configs/raw_manifest.study.yaml`.

A frozen version is never overwritten. To change a source, freeze it as a new version (`--version v2`); it
becomes the active one.

---

## 5. Building the processed data

From the repository root, one command runs the whole pipeline (a few minutes on a laptop CPU; log in
`logs/prepare_data_<date-time>.log`):

```bash
bash prepare_data.sh
```

It runs these steps, which can also be run one at a time:

| # | Script | What it does | Writes |
|:-:|---|---|---|
| 1 | `scripts/data/freeze_raw.py --verify` | checks the raw files against their checksums | — |
| 1b | `scripts/data/check_sources.py` | rows, period, time step and variables of every source | — |
| 2 | `scripts/data/clean.py` | converts every source to Gulf time; native-rate statistics; fills gaps ≤ 60 min; plausibility flags; clock checks; detects curtailment, outages and data artifacts as **exclusion periods** | `data/interim/`, `reports/data/data_audit.md` |
| 3 | `scripts/data/make_split.py` | the three walk-forward folds, by whole days | `configs/split.yaml` |
| 4 | `scripts/data/targets.py` | per fold: clear-sky power model (fitted tracker geometry + month × hour correction), clear-sky index **k\*** and input normalisation; ramp labels and day variability (fitted on fold 1) | `data/processed/`, `configs/folds/`, `configs/ramp_definition.yaml`, `configs/day_variability.yaml`, `reports/data/targets_report.md` |
| 5 | `scripts/data/samples.py` | per fold: the index of forecast issue times (daylight, outside exclusions), with ramp and day-class columns | `data/processed/<fold>/samples.parquet`, `reports/data/samples_report.md` |

The configs written by steps 3–4 are versioned with the values of the study. With the study's raw files,
the pipeline reproduces them (only the header line with the date and commit changes). With other data they
change, and so do the results. `configs/sky_classes.yaml` holds the frozen day-class thresholds of the
study; for new data, copy `variable_if_variability_above` and `highly_variable_if_variability_above` from
`configs/day_variability.yaml` into its `low_max` and `high_min`.

Then check the data (see also [section 0](#0-constructing-the-dataset-step-by-step), step 6):

```bash
uv run pytest -q tests        # the data checks run once data/interim/ and data/processed/ exist
```

---

## 6. What the pipeline produces

| Path | Contents |
|---|---|
| `data/interim/<series_id>.parquet` | one cleaned series per variable: `timestamp_gst`, `value`, `filled`, `flag` |
| `data/interim/series.csv` | catalogue: source, unit, group, native rate, value type of every series |
| `data/interim/exclusions.parquet` | excluded periods (curtailment, outage, data gap, data artifact) |
| `data/processed/<fold>/target.parquet` | per minute: `timestamp_gst`, `power_mw`, `p_clear_mw`, `poa_clear`, `ghi_clear`, `kstar`, `elevation`, `excluded`, `split` |
| `data/processed/<fold>/samples.parquet` | one row per issue time `t0`: `issue_time`, `date`, `block` (train/val/test), `n_valid_horizons`, `stride_phase`, day class, ramp flags (`ramp_P99_w5`, `ramp_P99_w15`, …) |
| `data/processed/ramp_labels.parquet`, `ramp_events.parquet` | ramp labels (15 definitions × up/down) and ramp events |
| `data/processed/sky_class.csv` | one row per day: `kstar_mean`, `variability` (index used for the day classes), `usable_min` |
| `reports/data/` | data audit, target and sample reports with figures (not in git: they show plant data) |

Everything in this table is generated locally and never committed.

---

## 7. Conventions and decisions

- **Clock.** Everything runs in Gulf time (Asia/Dubai, UTC+4, no daylight saving). The raw files keep their
  own clocks; `configs/sources.yaml` states each one.
- **No missing-data study.** Gaps ≤ 60 min are interpolated. For longer gaps only the missing time stamps
  are dropped. Nothing else is removed.
- **Exclusions are per forecast.** Curtailment, outages, data gaps and one data artifact are stored as
  periods. A forecast is skipped when its input or target window overlaps one. The series themselves are
  not changed.
- **Flags are kept, not removed.** Implausible values are flagged; derates (smooth scaled-down output) stay
  in the data.
- **Availability.** Sensors: immediate. MERRA-2: at the end of its averaging hour. IRBT: at scan time.
  MERRA-2 is a reanalysis that stands in for an operational product.
- **Walk-forward folds** (expanding window, set in `configs/project.yaml`):

  | Fold | Train | Validation | Test |
  |---|---|---|---|
  | fold1 | 2023-05-18 – 2024-04-30 | May–Jul 2024 | Aug–Dec 2024 |
  | fold2 | 2023-05-18 – 2024-09-30 | Oct–Dec 2024 | Jan–May 2025 |
  | fold3 | 2023-05-18 – 2025-02-28 | Mar–May 2025 | Jun–Oct 2025 |

- **Fitted per fold:** clear-sky model, k\*, normalisation. **Fitted once, on fold 1 training days:** ramp
  and day-class definitions.

---

## 8. Synthetic sample for the unit tests

`scripts/data/make_synthetic.py` writes a 14-day synthetic data set with the schema of `data/interim/`
(and a target table and one fold) to `data/sample/`. It needs no plant data, and `tests/conftest.py` builds
it automatically before the tests. It is for testing the code only, not for forecasting.
