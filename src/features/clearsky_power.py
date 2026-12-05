"""Clear-sky POA and clear-sky AC power for the plant.

The tracker geometry is not documented, so it is fitted to measured POA on clear training
days (fit_tracker). Clear-sky power uses only quantities known in advance at any time:
sun position, clear-sky irradiance and a training-day air-temperature climatology, so it
can be computed for a target time at the issue time without leakage.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pvlib

from src.features.solar import location, plant

GAMMA_PDC = 0.0          # temperature coefficient (1/K). 0: no temperature setting reduced the bias
NOCT_RISE_K = 0.0        # 0: the month x hour
                         # correction below absorbs temperature together with the other effects
INVERTER_EFF = 0.98


def clearsky_inputs(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Sun position and Ineichen clear-sky irradiance (W/m2)."""
    loc = location()
    sp = loc.get_solarposition(index)
    cs = loc.get_clearsky(index, model="ineichen", solar_position=sp)
    return pd.DataFrame({
        "elevation": sp.elevation, "apparent_zenith": sp.apparent_zenith, "zenith": sp.zenith,
        "azimuth": sp.azimuth, "ghi_cs": cs.ghi, "dni_cs": cs.dni, "dhi_cs": cs.dhi,
        "dni_extra": pvlib.irradiance.get_extra_radiation(index),
    })


def tracker_poa(cs: pd.DataFrame, max_angle: float, gcr: float, backtrack: bool = True,
                axis_azimuth: float = 180.0, albedo: float = 0.35) -> pd.Series:
    """Front-side clear-sky POA (W/m2) of a single-axis tracker."""
    tr = pvlib.tracking.singleaxis(cs.apparent_zenith, cs.azimuth, axis_tilt=0, axis_azimuth=axis_azimuth,
                                   max_angle=max_angle, backtrack=backtrack, gcr=gcr)
    tilt = tr.surface_tilt.fillna(0)
    azim = tr.surface_azimuth.fillna(axis_azimuth + 90)
    poa = pvlib.irradiance.get_total_irradiance(tilt, azim, cs.zenith, cs.azimuth, cs.dni_cs, cs.ghi_cs,
                                                cs.dhi_cs, dni_extra=cs.dni_extra, albedo=albedo,
                                                model="haydavies")
    return poa.poa_global.fillna(0).clip(lower=0).where(cs.elevation > 0, 0.0)


def fit_tracker(poa_meas: pd.Series, cs: pd.DataFrame, max_angles=tuple(range(30, 66, 5)),
                gcrs=tuple(np.round(np.arange(0.3, 0.81, 0.05), 2)), backtracks=(True, False)) -> pd.DataFrame:
    """Grid search over rotation limit and ground coverage ratio on clear minutes.

    For each geometry, a single scale factor a minimises sum (poa_meas - a * poa_cs)^2
    (absorbing sensor calibration and clear-sky model bias); the geometry with the lowest
    relative RMSE wins. Returns all candidates sorted by error.
    """
    rows = []
    sun = cs.elevation > 5
    y = poa_meas[sun]
    for max_angle, gcr, bt in itertools.product(max_angles, gcrs, backtracks):
        if not bt and gcr != gcrs[0]:
            continue  # without backtracking the GCR has no effect on POA
        x = tracker_poa(cs, max_angle, gcr, backtrack=bt)[sun]
        a = float((x * y).sum() / (x * x).sum())
        rmse = float(np.sqrt(((y - a * x) ** 2).mean()))
        rows.append({"max_angle": max_angle, "gcr": gcr, "backtrack": bt, "scale": a,
                     "rel_rmse": rmse / float(y.mean())})
    return pd.DataFrame(rows).sort_values("rel_rmse").reset_index(drop=True)


def cell_temperature(poa: pd.Series, air_temp: pd.Series) -> pd.Series:
    return air_temp + NOCT_RISE_K * poa / 800.0


def temperature_climatology(air_temp: pd.Series) -> pd.DataFrame:
    """Mean air temperature by month and hour (pass training days only)."""
    t = air_temp.to_frame("t")
    return t.groupby([t.index.month, t.index.hour]).t.mean().unstack()


def climatological_temp(index: pd.DatetimeIndex, clim: pd.DataFrame) -> pd.Series:
    vals = clim.to_numpy()[index.month - 1, index.hour]
    return pd.Series(vals, index=index)


def clearsky_power(poa_cs: pd.Series, air_temp: pd.Series, scale_mw_per_kw_m2: float, cap_mw: float) -> pd.Series:
    """PVWatts-style DC power from clear-sky POA, temperature-corrected, then AC with clipping."""
    pdc = scale_mw_per_kw_m2 * poa_cs / 1000.0 * (1 + GAMMA_PDC * (cell_temperature(poa_cs, air_temp) - 25.0))
    return (INVERTER_EFF * pdc).clip(lower=0, upper=cap_mw)


def tracker_params() -> dict:
    return plant()["tracker"]


# --------------------------------------------------------------------------------------
# Month x hour correction (fitted on clear training minutes)
# --------------------------------------------------------------------------------------

HOURS = np.arange(24)


def fit_correction(ratio: pd.Series, min_count: int = 60, hour_window: int = 1,
                   censored: pd.Series | None = None, cap_ratio: pd.Series | None = None) -> pd.DataFrame:
    """Median measured/model ratio per (month, hour) on clear minutes, filled and smoothed.

    `censored` marks minutes where measured power sits at the export limit: their true ratio is
    only known to be at least the observed one, so they count as +infinity in the median. If
    that makes a cell's median infinite (most of its clear minutes are capped), the cell gets
    the factor that lifts the model to the cap (median of `cap_ratio` = cap / model).
    Sparse cells (< min_count minutes) are filled from neighbouring months at the same hour;
    then a circular 3-month moving average (and an optional moving average over `hour_window`
    hours; default 1 = none, because the sunrise/sunset shape is steep) smooths the table. Hours with no sun
    stay 1.0. Returns a 12 x 24 table (rows month 1..12, columns hour 0..23).
    """
    keys = [ratio.index.month, ratio.index.hour]
    r = ratio if censored is None else ratio.where(~censored.reindex(ratio.index, fill_value=False), np.inf)
    g = r.groupby(keys)
    med = g.median().where(g.size() >= min_count)
    if censored is not None:
        lift = cap_ratio.reindex(ratio.index).groupby(keys).median()
        med = med.where(~np.isinf(med), lift)
    med = med.unstack().reindex(index=range(1, 13), columns=HOURS)
    # fill sparse cells from the nearest months (circular), same hour
    filled = med.copy()
    for k in range(1, 7):
        nb = (med.shift(k).fillna(med.shift(k - 12)) + med.shift(-k).fillna(med.shift(12 - k))) / 2
        filled = filled.fillna(nb).fillna(med.shift(k).fillna(med.shift(k - 12))).fillna(med.shift(-k).fillna(med.shift(12 - k)))
    has_sun = filled.notna().any(axis=0)
    ext = pd.concat([filled.iloc[-1:], filled, filled.iloc[:1]])          # circular in months
    smooth = ext.rolling(3, center=True, min_periods=1).mean().iloc[1:-1]
    smooth = smooth.T.rolling(hour_window, center=True, min_periods=1).mean().T  # across hours
    smooth.loc[:, ~has_sun] = np.nan
    return smooth.ffill(axis=1).bfill(axis=1).fillna(1.0)


def apply_correction(index: pd.DatetimeIndex, table: pd.DataFrame) -> pd.Series:
    """Correction factor per timestamp, linearly interpolated between hour centres."""
    t = np.asarray(table, dtype=float)  # 12 x 24
    hour = index.hour + index.minute / 60 - 0.5          # hour-centre coordinates
    h0 = np.floor(hour).astype(int)
    w = hour - h0
    m = index.month - 1
    v = (1 - w) * t[m, h0 % 24] + w * t[m, (h0 + 1) % 24]
    return pd.Series(v, index=index)
