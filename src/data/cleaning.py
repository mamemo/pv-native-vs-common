"""Cleaning: native-rate statistics, gap completion, plausibility flags,
clock checks, and curtailment/outage detection.

Rules and thresholds live in configs/cleaning.yaml; scripts/data/clean.py runs everything.
Nothing here edits raw files, and no value is ever removed except missing ones.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def cleaning_config() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "cleaning.yaml").read_text())


def bool_runs(mask: pd.Series) -> pd.DataFrame:
    """Maximal runs of True in a time-indexed boolean series: start, end, n (rows)."""
    m = mask.to_numpy(dtype=bool)
    if not m.any():
        return pd.DataFrame(columns=["start", "end", "n"])
    edges = np.diff(np.concatenate([[False], m, [False]]).astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return pd.DataFrame({"start": mask.index[starts], "end": mask.index[ends], "n": ends - starts + 1})


# --------------------------------------------------------------------------------------
# Native rate and gaps
# --------------------------------------------------------------------------------------

def rate_stats(index: pd.DatetimeIndex) -> dict:
    """Median and spread of the time step between consecutive observations (minutes)."""
    dt = index.to_series().diff().dropna().dt.total_seconds() / 60
    return {
        "median_dt_min": float(dt.median()),
        "p5_dt_min": float(dt.quantile(0.05)),
        "p95_dt_min": float(dt.quantile(0.95)),
        "duplicate_share": float(index.duplicated().mean()),
    }


def complete_series(values: pd.Series, rate_min: int, max_fill_min: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make a series complete at its native rate.

    Missing values (NaN in the file, or timestamps absent from the file) in gaps of up to
    `max_fill_min` are linearly interpolated in time. In longer gaps, and at the very
    start or end of the series where there is nothing to interpolate from, only the
    missing timestamps are removed. Returns (table with value/filled, removed gaps).
    """
    if values.index.has_duplicates:
        raise ValueError(f"{values.name}: duplicate timestamps")
    grid = pd.date_range(values.index[0], values.index[-1], freq=f"{rate_min}min")
    if not values.index.isin(grid).all():
        raise ValueError(f"{values.name}: timestamps off the {rate_min}-min grid")

    v = values.reindex(grid)
    runs = bool_runs(v.isna())
    interpolated = v.interpolate(method="time", limit_area="inside")
    filled = pd.Series(False, index=grid)
    removed = []
    for r in runs.itertuples():
        inside = r.start > grid[0] and r.end < grid[-1]
        if inside and r.n * rate_min <= max_fill_min:
            v.loc[r.start:r.end] = interpolated.loc[r.start:r.end]
            filled.loc[r.start:r.end] = True
        else:
            removed.append({"start": r.start, "end": r.end, "missing_timestamps": r.n,
                            "minutes": r.n * rate_min})
    out = pd.DataFrame({"value": v, "filled": filled}).dropna(subset=["value"])
    return out, pd.DataFrame(removed, columns=["start", "end", "missing_timestamps", "minutes"])


# --------------------------------------------------------------------------------------
# Plausibility flags (reported, never removed)
# --------------------------------------------------------------------------------------

def _add(flags: pd.Series, mask: pd.Series, name: str) -> pd.Series:
    mask = mask.reindex(flags.index, fill_value=False).fillna(False).astype(bool)
    return flags.where(~mask, flags.where(flags == "", flags + ";") + name)


def plausibility_flags(series_id: str, s: pd.Series, solar: pd.DataFrame | None = None) -> pd.Series:
    """Semicolon-separated flag names per value ('' = no flag).

    `solar` (sensor series only) has columns elevation, ghi_cs, dni_cs, dhi_cs on the
    same index.
    """
    cfg = cleaning_config()["plausibility"]
    flags = pd.Series("", index=s.index, dtype=object)

    lo, hi = cfg["ranges"].get(series_id, [None, None])
    if lo is not None:
        flags = _add(flags, s < lo, "below_range")
    if hi is not None:
        flags = _add(flags, s > hi, "above_range")
    if any(series_id.endswith(sfx) for sfx in cfg["nonnegative_suffixes"]):
        flags = _add(flags, s < 0, "negative")

    if solar is not None:
        fac, margin = cfg["irradiance_clear_sky_factor"], cfg["irradiance_margin_wm2"]
        if series_id == "ghi":
            flags = _add(flags, s > fac * solar.ghi_cs + margin, "above_clear_sky")
        if series_id == "poa_irrad":
            flags = _add(flags, s > fac * (solar.dni_cs + solar.dhi_cs) + margin, "above_clear_sky")
        if series_id in ("ghi", "poa_irrad"):
            flags = _add(flags, s < 0, "negative")
            flags = _add(flags, (solar.elevation < -5) & (s > cfg["night_irradiance_wm2"]), "night_irradiance")

        daylight = solar.elevation > 5
        same = s.diff().eq(0)
        for r in bool_runs(same & daylight).itertuples():
            if r.n + 1 >= cfg["flatline_min"]:
                flags = _add(flags, pd.Series(True, index=s.loc[r.start:r.end].index), "flatline")

        thr = cfg["spike_threshold"].get(series_id)
        if thr is not None:
            prev, nxt = s.shift(1), s.shift(-1)
            up = (s - prev > thr) & (s - nxt > thr)
            down = (prev - s > thr) & (nxt - s > thr)
            neighbours_agree = (nxt - prev).abs() < thr / 2
            flags = _add(flags, (up | down) & neighbours_agree, "spike")
    return flags


# --------------------------------------------------------------------------------------
# Clock check
# --------------------------------------------------------------------------------------

def sensor_clock_offset(ghi: pd.Series, ghi_cs: pd.Series, max_lag: int) -> pd.DataFrame:
    """Per clear day, the shift (minutes) that best aligns measured GHI with clear-sky GHI.

    Positive offset = the measured curve appears later than the clear-sky curve, i.e. the
    sensor timestamps run ahead of true time; corrected time = timestamp - offset.
    """
    rows = []
    for day, g in ghi.groupby(ghi.index.date):
        cs = ghi_cs.loc[g.index]
        sun = cs > 50
        if sun.sum() < 300:
            continue
        kt = (g / cs)[sun]
        if not (kt.between(0.85, 1.25).mean() > 0.97 and kt.diff().abs().max() < 0.05):
            continue  # not a clear, smooth day
        best, best_err = 0, np.inf
        for lag in range(-max_lag, max_lag + 1):
            shifted = cs.shift(lag)[sun]
            a = (g[sun] * shifted).sum() / (shifted ** 2).sum()  # least-squares scale
            err = ((g[sun] - a * shifted) ** 2).mean()
            if err < best_err:
                best, best_err = lag, err
        rows.append({"day": pd.Timestamp(day), "offset_min": best})
    return pd.DataFrame(rows)


def lagged_correlation(a: pd.Series, b: pd.Series, lags_min: list[int]) -> pd.Series:
    """corr(a(t), b(t + lag)) for each lag; both series on the same regular index."""
    return pd.Series({lag: a.corr(b.shift(-lag)) for lag in lags_min}, name="corr")


# ======================================================================================
# >>>>>>>>>>>>>>>>>>>>>>>   CURTAILMENT AND OUTAGE DETECTION   <<<<<<<<<<<<<<<<<<<<<<<<<<
# ======================================================================================
# No curtailment or outage logs exist for this plant, so both are detected from the data.
#
# Curtailment = the plant produces clearly less than its irradiance allows, at a time
# when the sky is clear and stable, so clouds cannot explain the shortfall:
#   1. Clear and stable sky at BOTH sensors over a 15-min window:
#        measured GHI / clear-sky GHI in [0.85, 1.25] with std < 0.02, and
#        POA relative std < 3 %, and POA > 300 W/m2.
#   2. Expected power = min(k_month x POA, capacity), where k_month is the 90th
#      percentile of the power/POA ratio over that month's clear, unclipped minutes.
#      (The 90th percentile stays correct even in heavily curtailed months; the median
#      does not.)
#   3. Shortfall: power < 0.85 x expected power.
#   4. Shortfall minutes form runs; runs separated by < 10 min are merged, and runs
#      shorter than 15 min are dropped.
#   5. Each remaining period is classified by its depth (median power / expected):
#        depth <= 0.75                      -> curtailment
#        0.75 < depth <= 0.85, >= 60 min,
#          power NOT following irradiance   -> curtailment (flat setpoint or regulation)
#        power following irradiance smoothly
#          (corr >= 0.9, std(P/expected) <= 0.02) -> derate: a smooth, scaled-down day
#          (heat, haze, soiling). Reported, NOT excluded: the model should learn it.
#        anything else (short, shallow)     -> cloud edge or sensor mismatch; ignored.
#   6. Each curtailment period is extended backwards and forwards while the 15-min
#      rolling median of power / expected stays below 0.85 (POA > 300 W/m2), so the part
#      of a curtailment where the sky test fails (e.g. noisy POA) is also covered.
#   7. Cloud veto (needs the satellite series): the two ground sensors are single points,
#      while the plant covers many km2, so a cloud can shade the array while both sensors
#      stay clear. A curtailment minute is re-labelled as cloud when there is cloud
#      evidence -- satellite IRBT (pixel 1.5 km from the plant) below 285 K, or GHI above
#      1.2 x clear-sky within +/- 15 min (cloud-edge reflection; catches broken cloud that
#      IRBT misses over hot summer ground) -- AND power jumps like cloud shadows (15-min
#      rolling median |dP| > 10 MW/min; setpoints move ~1 MW/min). The remaining minutes
#      are re-formed into periods of >= 15 min.
# Outage = power below 2 % of capacity while POA > 300 W/m2, for at least 5 minutes.
#
# The seasonal export limit (power flat near 1640 MW) is NOT curtailment: expected power
# is capped at capacity, so it never counts as a shortfall.
# Limitation: curtailment under cloudy skies cannot be told apart from cloud shading,
# so it goes undetected.
#
# Output: one row per period (start, end, reason, minutes, depth). Only reasons
# "curtailment" and "outage" become exclusions. The series are NOT changed: sample construction skips
# only the forecast examples whose windows overlap an excluded period.
# ======================================================================================

def detect_curtailment(sensor: pd.DataFrame, ghi_cs: pd.Series,
                       irbt: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (periods, per-minute diagnostics) for curtailment and outages.

    `irbt` (satellite cloud-top temperature, K) enables the cloud veto of step 7.
    """
    cfg = cleaning_config()["curtailment"]
    cap = cleaning_config()["reference_capacity_mw"]
    p, poa, ghi = sensor.active_power, sensor.poa_irrad, sensor.ghi
    w = cfg["clear_sky"]["window_min"]

    # 1. clear, stable sky at both sensors
    kt = (ghi / ghi_cs).where(ghi_cs > 50)
    poa_rel_std = poa.rolling(w, center=True).std() / poa.rolling(w, center=True).mean()
    lo, hi = cfg["clear_sky"]["ghi_kt_range"]
    clear = (
        kt.between(lo, hi)
        & (kt.rolling(w, center=True).std() < cfg["clear_sky"]["ghi_kt_max_std"])
        & (poa_rel_std < cfg["clear_sky"]["poa_max_rel_std"])
        & (poa > cfg["min_poa_wm2"])
    )

    # 2. expected power from a curtailment-robust monthly power/POA ratio
    ratio = p / poa
    month = p.index.tz_localize(None).to_period("M")
    ref = clear & (p < 0.95 * cap)
    k_month = ratio[ref].groupby(month[ref.to_numpy()]).quantile(cfg["expected_ratio_quantile"])
    k = pd.Series(k_month.reindex(month).to_numpy(), index=p.index)
    expected = np.minimum(k * poa, cap)

    # 3. shortfall under clear sky
    shortfall = clear & (p < cfg["shortfall_ratio"] * expected)

    # 4. runs -> periods (merge short breaks, drop short runs)
    candidates = _periods(shortfall, cfg["merge_gap_min"], cfg["min_duration_min"], "shortfall")

    # 5. classify each period: curtailment, derate (kept as data) or ignored
    curtail = _classify(candidates, p, expected, cfg)

    # 6. extend curtailment periods while the shortfall persists
    e = cfg["extend"]
    still_short = ((p / expected).rolling(e["rolling_window_min"], center=True).median() < e["max_ratio"]) \
        & (poa > cfg["min_poa_wm2"])
    curtail = _extend(curtail, still_short)

    # 7. cloud veto: satellite sees cloud AND power jumps like cloud shadows
    cloud = pd.Series(False, index=p.index)
    if irbt is not None and not curtail.empty:
        v = cfg["cloud_veto"]
        irbt_1min = irbt.reindex(p.index, method="nearest", tolerance=pd.Timedelta(minutes=v["irbt_tolerance_min"]))
        jumpy = p.diff().abs().rolling(v["window_min"], center=True).median() > v["jumpy_power_mw_per_min"]
        enhanced = kt.rolling(v["enhancement_window_min"], center=True, min_periods=1).max() > v["ghi_enhancement_kt"]
        cloud = ((irbt_1min < v["irbt_cloud_below_k"]) | enhanced) & jumpy
        curtail = _apply_veto(curtail, cloud, cfg["min_duration_min"])
    o = cfg["outage"]
    outage_mask = (p < o["max_power_frac"] * cap) & (poa > o["min_poa_wm2"])
    outages = _periods(outage_mask, 0, o["min_duration_min"], "outage")

    diag = pd.DataFrame({"clear": clear, "expected_mw": expected, "k_month": k, "shortfall": shortfall,
                         "cloud_veto": cloud, "outage": outage_mask})
    parts = [x for x in (curtail, outages) if not x.empty]
    periods = pd.concat(parts, ignore_index=True) if parts else curtail
    return periods, diag


def _classify(periods: pd.DataFrame, p: pd.Series, expected: pd.Series, cfg: dict) -> pd.DataFrame:
    rows = []
    for r in periods.itertuples():
        pp, ee = p.loc[r.start:r.end], expected.loc[r.start:r.end]
        rel = pp / ee
        depth = float(rel.median())
        with np.errstate(invalid="ignore", divide="ignore"):  # a perfectly flat setpoint has no correlation
            corr = pp.corr(ee)
        follows = (corr >= cfg["follows_irradiance"]["min_corr"]
                   and rel.std() <= cfg["follows_irradiance"]["max_rel_std"])
        if follows and depth > cfg["deep_shortfall_ratio"]:
            reason = "derate"
        elif depth <= cfg["deep_shortfall_ratio"] or r.minutes >= cfg["moderate_min_duration_min"]:
            reason = "curtailment"
        else:
            continue  # short and shallow: cloud edge or sensor mismatch
        rows.append({"start": r.start, "end": r.end, "reason": reason, "minutes": r.minutes,
                     "depth": round(depth, 3)})
    return pd.DataFrame(rows, columns=["start", "end", "reason", "minutes", "depth"])


def _extend(periods: pd.DataFrame, still_short: pd.Series) -> pd.DataFrame:
    """Grow curtailment periods over adjacent minutes where `still_short` holds, then merge."""
    if periods.empty:
        return periods
    runs = bool_runs(still_short)
    out = periods.copy()
    for i, r in out[out.reason == "curtailment"].iterrows():
        hit = runs[(runs.start <= r.end) & (runs.end >= r.start)]
        if not hit.empty:
            out.loc[i, "start"] = min(r.start, hit.start.min())
            out.loc[i, "end"] = max(r.end, hit.end.max())
    out = out.sort_values("start").reset_index(drop=True)
    merged = []
    for r in out.to_dict("records"):
        if merged and r["reason"] == merged[-1]["reason"] == "curtailment" and r["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], r["end"])
        else:
            merged.append(r)
    out = pd.DataFrame(merged)
    out["minutes"] = ((out.end - out.start).dt.total_seconds() / 60 + 1).astype(int)
    return out


def _apply_veto(periods: pd.DataFrame, veto: pd.Series, min_duration_min: int) -> pd.DataFrame:
    """Remove vetoed minutes from curtailment periods; keep remaining pieces >= min duration."""
    rows = []
    for r in periods.to_dict("records"):
        if r["reason"] != "curtailment":
            rows.append(r)
            continue
        keep = ~veto.loc[r["start"]:r["end"]]
        for piece in bool_runs(keep).itertuples():
            if piece.n >= min_duration_min:
                rows.append({**r, "start": piece.start, "end": piece.end, "minutes": int(piece.n)})
    return pd.DataFrame(rows, columns=periods.columns)


def _periods(mask: pd.Series, merge_gap_min: int, min_duration_min: int, reason: str) -> pd.DataFrame:
    runs = bool_runs(mask)
    if runs.empty:
        return pd.DataFrame(columns=["start", "end", "reason", "minutes"])
    merged = [runs.iloc[0].to_dict()]
    for r in runs.iloc[1:].itertuples():
        if (r.start - merged[-1]["end"]).total_seconds() / 60 - 1 < merge_gap_min:
            merged[-1]["end"] = r.end
        else:
            merged.append({"start": r.start, "end": r.end})
    out = pd.DataFrame(merged)[["start", "end"]]
    out["minutes"] = ((out.end - out.start).dt.total_seconds() / 60 + 1).astype(int)
    out["reason"] = reason
    return out[out.minutes >= min_duration_min][["start", "end", "reason", "minutes"]].reset_index(drop=True)
