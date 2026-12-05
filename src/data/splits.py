"""Walk-forward folds (configs/split.yaml, written by scripts/data/make_split.py).

Every fold is train / val / test by whole days (Gulf time). Target construction refits the clear-sky
model and the normalisation on each fold's training days; sample construction builds samples per fold.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = REPO_ROOT / "configs" / "split.yaml"


@lru_cache
def _split() -> dict:
    return yaml.safe_load(SPLIT_FILE.read_text())


def fold_names() -> list[str]:
    return list(_split()["folds"])


def fold_days(fold: str) -> dict[str, set]:
    """{"train": set(date), "val": ..., "test": ...} for one fold."""
    return {k: set(pd.to_datetime(v).date) for k, v in _split()["days"][fold].items()}


def definitions_fold() -> str:
    return _split()["definitions_fold"]


def label_index(index: pd.DatetimeIndex, fold: str) -> pd.Series:
    """'train' / 'val' / 'test' / 'none' for every timestamp, for one fold."""
    days = pd.Series(index.date, index=index)
    out = pd.Series("none", index=index)
    for k, v in fold_days(fold).items():
        out[days.isin(v)] = k
    return out
