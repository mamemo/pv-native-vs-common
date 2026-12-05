"""Forecast samples: one issue time t0 per daylight minute, per fold.

A sample uses inputs from (t0 - context, t0] and predicts k* at t0 + 1 ... t0 + horizon.
An issue time is kept when
  * the sun at t0 is above the elevation threshold,
  * its day belongs to the fold's train, val or test block,
  * no minute in [t0 - context, t0 + horizon] lies in an exclusion period
    (curtailment, outage, data gap, data artifact; data/interim/exclusions.parquet).
Target minutes with the sun below the threshold are masked (not dropped).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.store import Store, to_minutes


def build_index(store: Store, fold_days: dict[str, set], project: dict,
                sky: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Returns (sample index, counts of candidate / excluded issue times)."""
    ctx, hor = project["context_min"], project["horizon_min"]
    thr = project["solar_elevation_threshold_deg"]
    stride = project["train_issue_stride_min"]

    t = store.target_t
    assert np.all(np.diff(t) == 1), "target series must be a complete 1-min grid"
    ts = pd.to_datetime(t * 60_000_000_000, utc=True).tz_convert("Asia/Dubai")
    date = ts.date

    block = np.full(len(t), "", dtype=object)
    for name, days in fold_days.items():
        block[np.isin(date, list(days))] = name
    daylight = store.elevation > thr
    cand = daylight & (block != "")

    # any excluded minute in [t0 - ctx, t0 + hor]: rolling max over a centred window
    ex = pd.Series(store.excluded.astype(np.int8))
    touched = ex.rolling(ctx + hor + 1, min_periods=1).max().shift(-hor).fillna(1).astype(bool).to_numpy()
    # the window must also lie inside the data
    i = np.arange(len(t))
    inside = (i - ctx >= 0) & (i + hor < len(t))
    keep = cand & ~touched & inside

    # target mask: sun above the threshold at t0 + h, h = 1..hor
    sun = pd.Series(daylight.astype(np.int8))
    n_valid = sum(sun.shift(-h).fillna(0).to_numpy() for h in range(1, hor + 1)).astype(np.int16)

    idx = np.flatnonzero(keep)
    out = pd.DataFrame({
        "t0": t[idx],
        "issue_time": ts[idx],
        "date": date[idx],
        "block": block[idx],
        "n_valid_horizons": n_valid[idx],
    })
    out["stride_phase"] = (out.t0 % stride).astype(np.int8)  # training epoch e uses phase e % stride
    if sky is not None:
        s = sky.set_index("date")
        out["sky_class"] = s.sky_class.reindex(out.date).to_numpy()
        out["highly_variable"] = s.highly_variable.reindex(out.date).fillna(False).to_numpy(bool)
    counts = {b: {"daylight_issue_times": int((cand & (block == b)).sum()),
                  "excluded": int((cand & (block == b) & (touched | ~inside)).sum()),
                  "kept": int((keep & (block == b)).sum())} for b in fold_days}
    return out, counts


def target_window(store: Store, t0: np.ndarray, horizon: int, thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k*, mask and clear-sky power at t0 + 1 ... t0 + horizon. Arrays of shape (n, horizon)."""
    pos = np.searchsorted(store.target_t, t0)
    j = pos[:, None] + np.arange(1, horizon + 1)[None, :]
    y = store.kstar[j]
    mask = store.elevation[j] > thr
    return y, mask, store.p_clear[j]


def ramp_in_window(index: pd.DataFrame, labels: pd.DataFrame, ground_truth: str, horizon: int) -> pd.Series:
    """True where any ramp of `ground_truth` (up or down) occurs at t0 + 1 ... t0 + horizon."""
    lab = labels.set_index("timestamp_gst")
    flag = (lab[f"{ground_truth}_up"] | lab[f"{ground_truth}_down"]).astype(np.int8)
    t = to_minutes(lab.index)
    fwd = pd.Series(flag.to_numpy()[::-1]).rolling(horizon, min_periods=1).max().to_numpy()[::-1]
    # fwd[i] = any flag in [i, i + horizon - 1]; we need (t0, t0 + horizon] -> position t0 + 1
    pos = np.searchsorted(t, index.t0.to_numpy()) + 1
    return pd.Series(fwd[np.clip(pos, 0, len(fwd) - 1)].astype(bool), index=index.index)
