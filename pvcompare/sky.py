"""Day classes for the evaluation by sky condition (configs/sky_classes.yaml).

Every day gets a variability index: the standard deviation of the 1-min changes of k* over its daylight
minutes (sun above 10 deg, excluded periods left out; days need >= 240 such minutes). Two thresholds,
fitted once on the training days of fold 1 and used unchanged on every fold, split the days into three
classes:
    low variability     index <= low_max         (the valley of the bimodal log-index histogram, Otsu)
    medium variability  low_max < index <= high_min
    high variability    index > high_min         (90th percentile of the training days)
Only variability is used. Days with too few usable minutes get no class and are scored only in the
overall tables. A forecast belongs to the day of its issue time (Gulf time).
"""

from __future__ import annotations

import pvcompare  # noqa: F401

import numpy as np
import pandas as pd
import yaml

from pvcompare import REPO_ROOT, STUDY_ROOT
from src.eval.metrics import RAMP_SUBSETS, score, target_arrays

CLASSES = ("low variability", "medium variability", "high variability")
CFG = yaml.safe_load((STUDY_ROOT / "configs" / "sky_classes.yaml").read_text())


def day_classes() -> pd.Series:
    """date (datetime.date) -> class name; days without a class are left out."""
    d = pd.read_csv(REPO_ROOT / "data" / "processed" / "sky_class.csv", parse_dates=["date"])
    d = d[d.usable_min >= CFG["min_usable_minutes"]]
    v = d.variability.to_numpy()
    cls = np.where(v <= CFG["low_max"], CLASSES[0], np.where(v <= CFG["high_min"], CLASSES[1], CLASSES[2]))
    return pd.Series(cls, index=d.date.dt.date, name="sky")


def issue_classes(index: pd.DataFrame, t0: np.ndarray) -> np.ndarray:
    """Class of each issue time t0 (by its date in the sample index); '' when the day has no class."""
    dates = index.set_index("t0").loc[t0, "date"]
    dates = pd.to_datetime(dates).dt.date
    return dates.map(day_classes()).fillna("").to_numpy(str)


def evaluate_by_class(q: np.ndarray, t0: np.ndarray, store, index: pd.DataFrame, project: dict) -> pd.DataFrame:
    """Scores per sky class, on all samples of the class and on its ramp samples (long table:
    sky, subset, n_samples, n_days, horizon, metrics)."""
    truth = target_arrays(store, t0, project["horizon_min"], project["solar_elevation_threshold_deg"])
    cls = issue_classes(index, t0)
    idx = index.set_index("t0").loc[t0]
    dates = pd.to_datetime(idx["date"]).dt.date.to_numpy()
    frames = []
    for c in CLASSES:
        in_c = cls == c
        subsets = {"all": in_c, **{s: in_c & idx[s].to_numpy(bool) for s in RAMP_SUBSETS}}
        for name, sel in subsets.items():
            if sel.sum() == 0:
                continue
            df = score(q[sel], {k: v[sel] for k, v in truth.items()}, project["capacity_mw"],
                       project["focus_horizons_min"]).reset_index()
            df.insert(0, "sky", c)
            df.insert(1, "subset", name)
            df.insert(2, "n_samples", int(sel.sum()))
            df.insert(3, "n_days", int(len(set(dates[sel]))))
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
