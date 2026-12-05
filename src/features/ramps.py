"""Ramp labels on the 1-min power series.

15 ground truths = 5 windows x 3 rules, each labelled separately for up and down ramps:
  P99, P99.9    |dP_w(t)| >= the 99th / 99.9th percentile of |dP_w| over daylight,
                non-excluded minutes of TRAINING days, with dP_w(t) = P(t) - P(t - w)
  rate10        any 1-min change >= 10 % of capacity within (t - w, t]
Power is expressed as a fraction of capacity. Labels are for evaluation only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (1, 5, 15, 30, 60)
RULES = ("P99", "P99.9", "rate10")


def deltas(p_frac: pd.Series, w: int) -> pd.Series:
    """P(t) - P(t - w) on a complete 1-min series (NaN where t - w is not one row back w minutes)."""
    d = p_frac - p_frac.shift(w)
    gap = (p_frac.index.to_series().diff(w) != pd.Timedelta(minutes=w))
    return d.where(~gap)


def thresholds(p_frac: pd.Series, usable: pd.Series) -> dict:
    """{w: {"P99": theta, "P99.9": theta}} from |dP_w| on `usable` minutes (training daylight)."""
    out = {}
    for w in WINDOWS:
        a = deltas(p_frac, w).abs()[usable].dropna()
        out[w] = {"P99": float(a.quantile(0.99)), "P99.9": float(a.quantile(0.999))}
    return out


def label(p_frac: pd.Series, theta: dict, rate: float, daylight: pd.Series) -> pd.DataFrame:
    """Boolean columns '<rule>_w<w>_<up|down>' for every minute (False outside daylight)."""
    cols = {}
    d1 = deltas(p_frac, 1)
    for w in WINDOWS:
        dw = deltas(p_frac, w)
        for rule in ("P99", "P99.9"):
            cols[f"{rule}_w{w}_up"] = dw >= theta[w][rule]
            cols[f"{rule}_w{w}_down"] = dw <= -theta[w][rule]
        cols[f"rate10_w{w}_up"] = (d1 >= rate).astype(float).rolling(w, min_periods=1).max() > 0
        cols[f"rate10_w{w}_down"] = (d1 <= -rate).astype(float).rolling(w, min_periods=1).max() > 0
    lab = pd.DataFrame(cols, index=p_frac.index).fillna(False)
    return lab & daylight.to_numpy()[:, None]


def events(lab: pd.Series, p_mw: pd.Series, w: int) -> pd.DataFrame:
    """Merge consecutive flagged minutes into events: start, end, change_mw = P(end) - P(start - w)."""
    m = lab.to_numpy(dtype=bool)
    if not m.any():
        return pd.DataFrame(columns=["start", "end", "minutes", "change_mw"])
    edges = np.diff(np.concatenate([[False], m, [False]]).astype(int))
    s, e = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    idx = lab.index
    before = np.clip(s - w, 0, None)
    change = p_mw.to_numpy()[e] - p_mw.to_numpy()[before]
    return pd.DataFrame({"start": idx[s], "end": idx[e], "minutes": e - s + 1, "change_mw": change})
