"""Cleaning pipeline: raw sources -> clean, complete per-series files + exclusions + audit.

    uv run python scripts/data/clean.py

Writes (all timestamps in Gulf time, Asia/Dubai):
    data/interim/<series_id>.parquet   columns: timestamp_gst, value, filled, flag
    data/interim/series.csv            one row per series: source, unit, group, rate, value type
    data/interim/exclusions.parquet    periods sample construction must not use: curtailment, outage, data_gap
    reports/data/data_audit.md              the audit report (deliverable)
    reports/data/data_audit_series.csv      the per-series audit table
    reports/curtailment_periods.csv    every detected period, including derates (kept as data)
    reports/data/figures/cleaning/*.png

Rules: configs/cleaning.yaml. Curtailment detection: src/data/cleaning.py, detect_curtailment.
"""

from __future__ import annotations

import datetime as dt
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.cleaning import (  # noqa: E402
    cleaning_config,
    complete_series,
    detect_curtailment,
    lagged_correlation,
    plausibility_flags,
    rate_stats,
    sensor_clock_offset,
)
from src.data.sources import PROJECT_TZ, load_source, source_configs, variable_meta  # noqa: E402
from src.features.solar import location  # noqa: E402
from src.utils.repro import git_info  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)  # correlations of constant windows
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "data"
FIGS = REPORTS / "figures" / "cleaning"


def solar_context(index: pd.DatetimeIndex) -> pd.DataFrame:
    loc = location()
    cs = loc.get_clearsky(index, model="ineichen")
    sp = loc.get_solarposition(index)
    return pd.DataFrame({"elevation": sp.elevation, "ghi_cs": cs.ghi, "dni_cs": cs.dni, "dhi_cs": cs.dhi})


# ---------------------------------------------------------------------------------------
# Clock checks
# ---------------------------------------------------------------------------------------

def check_clocks(sensor: pd.DataFrame, solar: pd.DataFrame, irbt: pd.Series, cldtot: pd.Series) -> dict:
    cfg = cleaning_config()["clock"]
    offsets = sensor_clock_offset(sensor.ghi, solar.ghi_cs, cfg["max_lag_min"])
    median = float(offsets.offset_min.median()) if len(offsets) else 0.0

    day = solar.elevation > 10
    d_poa, d_ghi = sensor.poa_irrad.diff().where(day), sensor.ghi.diff().where(day)
    poa_ghi = lagged_correlation(d_poa, d_ghi, list(range(-10, 11)))

    kt = (sensor.ghi / solar.ghi_cs).where(solar.ghi_cs > 100).clip(0, 1.5)
    irbt_lags = list(range(-60, 61, 5))
    irbt_corr = pd.Series({lag: irbt.corr(kt.reindex(irbt.index + pd.Timedelta(minutes=lag)).set_axis(irbt.index))
                           for lag in irbt_lags})
    kt_hourly = kt.rolling(60, center=True, min_periods=45).mean()
    cld_lags = list(range(-180, 181, 30))
    cld_corr = pd.Series({lag: cldtot.corr(kt_hourly.reindex(cldtot.index + pd.Timedelta(minutes=lag)).set_axis(cldtot.index))
                          for lag in cld_lags})

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].hist(offsets.offset_min, bins=np.arange(-cfg["max_lag_min"] - 0.5, cfg["max_lag_min"] + 1), color="tab:blue")
    ax[0].set_title(f"Sensor GHI vs clear-sky: best shift per clear day\n(n={len(offsets)}, median {median:+.0f} min)", fontsize=9)
    ax[0].set_xlabel("offset (min)")
    ax[1].plot(poa_ghi.index, poa_ghi.values, "o-")
    ax[1].set_title("corr(ΔPOA(t), ΔGHI(t+lag)), daylight", fontsize=9)
    ax[1].set_xlabel("lag (min)")
    ax[2].plot(irbt_corr.index, irbt_corr.values, "o-", label="IRBT(t) vs kt(t+lag)")
    ax[2].plot(cld_corr.index, cld_corr.values, "s-", label="CLDTOT(t) vs hourly kt(t+lag)")
    ax[2].axvline(0, color="k", lw=0.5)
    ax[2].set_title("Satellite vs measured clear-sky index", fontsize=9)
    ax[2].set_xlabel("lag (min)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "clock_checks.png", dpi=100)
    plt.close(fig)

    return {
        "clear_days": len(offsets),
        "sensor_offset_median_min": median,
        "sensor_offset_iqr_min": (float(offsets.offset_min.quantile(0.25)), float(offsets.offset_min.quantile(0.75)))
        if len(offsets) else (0.0, 0.0),
        "poa_ghi_best_lag_min": int(poa_ghi.idxmax()),
        "irbt_best_lag_min": int(irbt_corr.idxmax()),
        "irbt_best_corr": float(irbt_corr.max()),
        "cldtot_best_lag_min": int(cld_corr.idxmin()),  # cloud fraction anti-correlates with kt
        "cldtot_best_corr": float(cld_corr.min()),
    }


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

def soiling_figure(sensor: pd.DataFrame, excluded_minutes: pd.Series) -> None:
    """Daily energy / daily POA irradiation, on minutes not excluded."""
    ok = ~excluded_minutes & (sensor.poa_irrad > 50)
    d = sensor[ok]
    daily = pd.DataFrame({
        "energy_mwh": d.active_power.resample("D").sum() / 60,
        "poa_kwh_m2": d.poa_irrad.resample("D").sum() / 60 / 1000,
    })
    daily = daily[daily.poa_kwh_m2 > 3]
    ratio = daily.energy_mwh / daily.poa_kwh_m2
    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.plot(ratio.index, ratio, ".", ms=3, alpha=0.6, label="daily")
    ax.plot(ratio.index, ratio.rolling(15, center=True).median(), "k-", lw=1.2, label="15-day rolling median")
    ax.set_ylabel("MWh per kWh/m² (POA)")
    ax.set_title("Performance ratio proxy (energy / POA irradiation): steps up = cleaning, slow declines = dust", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "soiling_ratio.png", dpi=100)
    plt.close(fig)


def curtailment_figure(periods: pd.DataFrame) -> None:
    month = periods.start.dt.tz_localize(None).dt.to_period("M")
    hours = periods.assign(month=month).pivot_table(index="month", columns="reason", values="minutes",
                                                    aggfunc="sum", fill_value=0) / 60
    full = pd.period_range("2023-05", "2025-11", freq="M")
    hours = hours.reindex(full, fill_value=0)
    fig, ax = plt.subplots(figsize=(13, 3.5))
    hours.plot.bar(ax=ax, stacked=True, color={"curtailment": "tab:orange", "derate": "tab:blue",
                                              "outage": "tab:red"}, width=0.85)
    ax.set_ylabel("hours")
    ax.set_title("Detected curtailment (excluded) and derate (kept) per month", fontsize=9)
    ax.set_xticklabels([str(p) for p in hours.index], rotation=90, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "curtailment_by_month.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Audit report
# ---------------------------------------------------------------------------------------

def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_audit(audit: pd.DataFrame, clock: dict, periods: pd.DataFrame, exclusions: pd.DataFrame,
                impact: dict, flag_counts: pd.DataFrame, shift_applied: float) -> None:
    cfg = cleaning_config()
    cur = periods[periods.reason == "curtailment"]
    der = periods[periods.reason == "derate"]
    gaps = exclusions[exclusions.reason == "data_gap"]
    profile = audit.groupby("rate_min").series_id.apply(lambda s: ", ".join(s)).reset_index()
    profile.columns = ["native rate (min)", "series"]
    git = git_info()

    text = f"""# Data audit report

Generated by `scripts/data/clean.py` on {dt.date.today().isoformat()} (commit `{git['commit'][:7]}`{', uncommitted changes' if git['dirty'] else ''}).
Rules and thresholds: `configs/cleaning.yaml`. All times are Gulf time (Asia/Dubai, UTC+4).

## Summary

- **{len(audit)} series** from 5 raw sources. After cleaning **no series contains a missing value**.
- **Gaps:** {int(audit.filled_values.sum())} missing values interpolated (gaps ≤ {cfg['gaps']['max_fill_min']} min);
  {int(audit.removed_timestamps.sum())} missing timestamps removed in {len(gaps)} longer gap(s), recorded as exclusion periods.
- **Curtailment:** {len(cur)} periods, {cur.minutes.sum() / 60:.0f} h on {cur.start.dt.date.nunique()} days, detected from
  the data (no operational logs exist). **Outages:** {int((periods.reason == 'outage').sum())}.
  **Derates** (smooth, scaled-down output, kept as data): {len(der)} periods, {der.minutes.sum() / 60:.0f} h.
- **Excluded forecast examples (estimate):** {impact['excluded_issue_times']:,} of {impact['issue_times']:,} daylight issue
  times ({impact['excluded_share']:.1%}) have an input or target window overlapping an exclusion period. No data
  values are removed for this; sample construction skips those examples.
- **Plausibility flags:** {int(audit.flagged_values.sum())} values flagged; all are kept (see below).
- **Clock:** sensor offset vs clear-sky timing {clock['sensor_offset_median_min']:+.0f} min (median over
  {clock['clear_days']} clear days); {'shift of ' + f'{shift_applied:+.0f} min applied' if shift_applied else 'no correction applied'}.

## Per-series table

{md_table(audit[["series_id", "source", "unit", "rate_min", "median_dt_min", "p5_dt_min", "p95_dt_min",
                 "raw_values", "missing_raw", "filled_values", "removed_timestamps", "flagged_values",
                 "first_gst", "last_gst"]])}

`missing_raw` counts missing values at the native rate in the raw file (NaN or absent timestamp).
`filled_values` were linearly interpolated; `removed_timestamps` lie in gaps longer than
{cfg['gaps']['max_fill_min']} min and are absent from the clean file.

## Resolution profile

{md_table(profile)}

Groups used by the experiments: **1 min** (inverter and weather
station), **30 min** (IRBT), **60 min** (MERRA-2 hourly averages, stamped at the interval
midpoint).

## Gaps

{md_table(gaps[["series_id", "start", "end", "minutes", "detail"]]) if len(gaps) else "No gaps longer than the fill limit."}

## Plausibility flags (kept, not removed)

{md_table(flag_counts) if len(flag_counts) else "No values flagged."}

The three IRBT values of 75 K (the GPM_MERGIR storage minimum) are kept by decision.

**Suspect sensor bias** (flagged, kept):
{chr(10).join(f"- {', '.join(sp['series'])}, {sp['start']} to {sp['end']}: {sp['note']}" for sp in cfg.get('suspect_periods', []))}
- A smaller step on 2023-08-23 (energy/POA −12 %, POA/GHI +9 % for about six weeks) is
  ambiguous between plant soiling and an irradiance-sensor change; it is not flagged.

## Clock alignment

![clock checks](figures/phase2/clock_checks.png)

- Sensor GHI vs clear-sky GHI: best shift per clear day, median {clock['sensor_offset_median_min']:+.0f} min,
  interquartile range {clock['sensor_offset_iqr_min'][0]:+.0f} to {clock['sensor_offset_iqr_min'][1]:+.0f} min.
  Correction threshold: |offset| ≥ {cfg['clock']['correct_if_abs_offset_min']} min.
- POA vs GHI (1-min changes): peak correlation at lag {clock['poa_ghi_best_lag_min']:+d} min.
- IRBT vs measured clear-sky index: peak correlation {clock['irbt_best_corr']:.2f} at lag {clock['irbt_best_lag_min']:+d} min.
- MERRA-2 CLDTOT vs hourly clear-sky index: strongest (negative) correlation {clock['cldtot_best_corr']:.2f} at lag
  {clock['cldtot_best_lag_min']:+d} min. The MERRA-2 grid point is 22.7 km away, so the match is weak.
- Satellite timestamps are UTC from the providers and are not shifted.

## Curtailment and outages

Detected by `detect_curtailment` in `src/data/cleaning.py` (rule documented there and in
`configs/cleaning.yaml`): clear, stable sky at both sensors; power below 85 % of the power
POA predicts for at least 15 min; deep shortfalls (≤ 75 %) always count, moderate ones only if
they last ≥ 60 min and power does not follow irradiance; each period is extended while the
shortfall persists; finally a **satellite cloud veto** removes minutes where IRBT shows cloud
over the plant (< 285 K) or GHI shows cloud-edge enhancement (> 1.2 x clear-sky), and power
jumps like cloud shadows (> 10 MW/min). Smooth,
scaled-down periods are labelled **derate** and kept as data. Curtailment under cloudy skies
cannot be told apart from cloud shading and is not detected.

![curtailment by month](figures/phase2/curtailment_by_month.png)

Every period is listed in `reports/curtailment_periods.csv`.

## Soiling

![soiling](figures/phase2/soiling_ratio.png)

Energy per unit of POA irradiation, per day, on non-excluded minutes. Not modelled; noted for
the report. Seasonal swings also include temperature and the tracker/POA-sensor geometry.

## Exclusions file

`data/interim/exclusions.parquet` holds {len(exclusions)} periods
({', '.join(f'{k}: {v}' for k, v in exclusions.reason.value_counts().items())}). Sample construction skips any
issue time whose input window (t₀ − 2 h to t₀) or target window (t₀ to t₀ + 60 min) overlaps one.
"""
    (REPORTS / "data_audit.md").write_text(text)


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------

def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    cfg = cleaning_config()
    sources = source_configs()

    print("loading sources ...")
    frames = {name: load_source(name) for name in sources}

    # --- clock check and (optional) sensor correction --------------------------------
    sensor = frames["sensor"]
    solar = solar_context(sensor.index)
    clock = check_clocks(sensor, solar, frames["irbt"].IRBT_K.dropna(), frames["merra2_cloud"].CLDTOT)
    shift = 0.0
    if abs(clock["sensor_offset_median_min"]) >= cfg["clock"]["correct_if_abs_offset_min"]:
        shift = -clock["sensor_offset_median_min"]
        sensor.index = sensor.index + pd.Timedelta(minutes=shift)
        frames["sensor"] = sensor
        solar = solar_context(sensor.index)
    print(f"clock: sensor offset {clock['sensor_offset_median_min']:+.0f} min, shift applied {shift:+.0f} min")

    # --- per series: rates, completion, flags, write ----------------------------------
    audit_rows, catalogue, exclusions, flag_rows = [], [], [], []
    for name, cfg_src in sources.items():
        rate = int(cfg_src.get("interval_min", 1))
        for var, meta in variable_meta(name).items():
            raw = frames[name][var]
            stats = rate_stats(raw.dropna().index)
            grid_len = len(pd.date_range(raw.index[0], raw.index[-1], freq=f"{rate}min"))
            clean, removed = complete_series(raw, rate, cfg["gaps"]["max_fill_min"])
            sol = solar.reindex(clean.index) if name == "sensor" else None
            clean["flag"] = plausibility_flags(var, clean.value, sol)
            for sp in cfg.get("suspect_periods", []):
                if var in sp["series"]:
                    end = pd.Timestamp(sp["end"], tz=clean.index.tz) + pd.Timedelta(days=1)
                    inside = (clean.index >= pd.Timestamp(sp["start"], tz=clean.index.tz)) & (clean.index < end)
                    clean.loc[inside, "flag"] = clean.flag[inside].where(clean.flag[inside] == "",
                                                                          clean.flag[inside] + ";") + "suspect_sensor_bias"
            out = clean.rename_axis("timestamp_gst").reset_index()
            out.to_parquet(INTERIM / f"{var}.parquet", index=False)

            for r in removed.itertuples():
                exclusions.append({"start": r.start, "end": r.end, "reason": "data_gap", "series_id": var,
                                   "minutes": r.minutes, "detail": f"{r.missing_timestamps} missing timestamps removed"})
            flags = clean.flag[clean.flag != ""].str.split(";").explode()
            for f, n in flags.value_counts().items():
                flag_rows.append({"series_id": var, "flag": f, "values": int(n)})
            audit_rows.append({
                "series_id": var, "source": name, "unit": meta["unit"], "group": meta["group"], "rate_min": rate,
                **{k: round(v, 3) for k, v in stats.items()},
                "raw_values": int(raw.notna().sum()), "missing_raw": grid_len - int(raw.notna().sum()),
                "filled_values": int(clean.filled.sum()), "removed_timestamps": int(removed.missing_timestamps.sum()),
                "flagged_values": int((clean.flag != "").sum()),
                "first_gst": f"{clean.index[0]:%Y-%m-%d %H:%M}", "last_gst": f"{clean.index[-1]:%Y-%m-%d %H:%M}",
            })
            catalogue.append({"series_id": var, "source": name, "unit": meta["unit"], "group": meta["group"],
                              "rate_min": rate, "value_type": cfg_src["value_type"],
                              "timestamp_marks": cfg_src["timestamp_marks"]})
            print(f"  {var:<12s} rate {rate:>2d} min  filled {int(clean.filled.sum()):>3d}  "
                  f"removed {int(removed.missing_timestamps.sum()):>3d}  flagged {int((clean.flag != '').sum()):>5d}")

    # =================================================================================
    # >>> CURTAILMENT AND OUTAGE DETECTION happens here: detect_curtailment() in
    # >>> src/data/cleaning.py. Curtailment and outage periods become exclusions;
    # >>> derates are reported but kept as data.
    # =================================================================================
    print("detecting curtailment and outages ...")
    irbt_clean = pd.read_parquet(INTERIM / "IRBT_K.parquet").set_index("timestamp_gst").value
    periods, diag = detect_curtailment(frames["sensor"], solar.ghi_cs, irbt_clean)
    vetoed_minutes = int(diag.cloud_veto.sum())
    periods.to_csv(REPORTS / "curtailment_periods.csv", index=False)
    for r in periods[periods.reason.isin(["curtailment", "outage"])].itertuples():
        exclusions.append({"start": r.start, "end": r.end, "reason": r.reason, "series_id": "active_power",
                           "minutes": r.minutes, "detail": f"median power / expected = {r.depth}"})

    for m in cfg.get("manual_exclusions", []):
        start, end = pd.Timestamp(m["start"], tz=PROJECT_TZ), pd.Timestamp(m["end"], tz=PROJECT_TZ)
        exclusions.append({"start": start, "end": end, "reason": "data_artifact", "series_id": "sensor",
                           "minutes": int((end - start).total_seconds() / 60) + 1, "detail": " ".join(m["note"].split())})

    exclusions = pd.DataFrame(exclusions, columns=["start", "end", "reason", "series_id", "minutes", "detail"])
    exclusions = exclusions.sort_values("start").reset_index(drop=True)
    exclusions.to_parquet(INTERIM / "exclusions.parquet", index=False)
    pd.DataFrame(catalogue).to_csv(INTERIM / "series.csv", index=False)

    # --- impact on forecast examples (estimate with the sample construction window definition) ----
    elev = solar.elevation
    issue = elev.index[elev > 10]
    excluded = pd.Series(False, index=frames["sensor"].index)
    for r in exclusions.itertuples():
        excluded.loc[r.start:r.end] = True
    # an issue time t0 is affected if any excluded minute lies in [t0 - 120, t0 + 60]
    hit = excluded.astype(int).rolling(181, min_periods=1).max().shift(-60).reindex(issue).fillna(0).astype(bool)
    impact = {"issue_times": len(issue), "excluded_issue_times": int(hit.sum()), "excluded_share": hit.mean()}

    # --- figures and report -----------------------------------------------------------
    soiling_figure(frames["sensor"], excluded)
    curtailment_figure(periods)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(REPORTS / "data_audit_series.csv", index=False)
    flag_counts = pd.DataFrame(flag_rows, columns=["series_id", "flag", "values"])
    write_audit(audit, clock, periods, exclusions, impact, flag_counts, shift)
    print(f"excluded issue times: {impact['excluded_issue_times']:,} / {impact['issue_times']:,} "
          f"({impact['excluded_share']:.1%})")
    print("wrote data/interim/, reports/data/data_audit.md, reports/data/figures/cleaning/")


if __name__ == "__main__":
    main()
