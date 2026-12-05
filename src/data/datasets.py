"""Loaders for every input representation. All read the same sample index
and return the same targets; only the inputs differ.

    NativeDataset   observation lists (time, value, series) -- HyperIMTS, ReIMTS
                    (training blocks rotate through issue-time offsets per epoch; see _Base)
                    regimes with ffill_1min: every series forward-filled to the 1-min grid
    GridDataset     dense [context, n_series] 1-min grid    -- iTransformer, PatchTST
    lag_features    one row of hand-made features per sample -- LightGBM

Window rule for every representation: an observation enters a sample at issue time t0 when
its timestamp t satisfies t0 - context < t <= t0 and it is available (avail <= t0). On the
grid, the value at minute tau is the latest observation available at tau.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.samples import target_window
from src.data.store import Obs, View


def window(o: Obs, t0: int, context: int) -> slice:
    """Indices of observations with t0 - context < t <= t0 and avail <= t0."""
    lo = np.searchsorted(o.t, t0 - context, side="right")
    hi = np.searchsorted(o.avail, t0, side="right")
    return slice(lo, max(lo, hi))


def grid_values(o: Obs, taus: np.ndarray) -> np.ndarray:
    """Value of the latest observation available at each minute in `taus` (NaN if none yet)."""
    k = np.searchsorted(o.avail, taus, side="right") - 1
    out = o.v[np.clip(k, 0, None)].copy()
    out[k < 0] = np.nan
    return out


class _Base(Dataset):
    """Training blocks rotate through issue times: each epoch uses every `stride`-th minute with
    a different offset (epoch e uses minutes with t0 % stride == e % stride), so over `stride`
    epochs every issue time is used, at the cost of one subsample per epoch. Call set_epoch(e)
    at the start of every epoch (src/training.py does). Validation and test use every minute.
    Pass stride=1 to train on every issue time in every epoch."""

    def __init__(self, store, view: View, index: pd.DataFrame, project: dict, block: str,
                 stride: int | None = None):
        sel = index[index.block == block]
        self.t0_all = sel.t0.to_numpy(np.int64)
        self.stride = (project["train_issue_stride_min"] if stride is None else stride) if block == "train" else 1
        self.store = store
        self.view = view
        self.names = view.names
        self.context = project["context_min"]
        self.horizon = project["horizon_min"]
        self.thr = project["solar_elevation_threshold_deg"]
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if self.stride == 1:
            self.t0 = self.t0_all
        else:
            self.t0 = self.t0_all[self.t0_all % self.stride == epoch % self.stride]

    def __len__(self) -> int:
        return len(self.t0)

    def _targets(self, i: int) -> dict:
        y, m, pc = target_window(self.store, self.t0[i:i + 1], self.horizon, self.thr)
        return {"y": torch.from_numpy(y[0]), "y_mask": torch.from_numpy(m[0]),
                "p_clear": torch.from_numpy(pc[0]), "t0": torch.tensor(self.t0[i])}

    def grid(self, i: int) -> np.ndarray:
        taus = self.t0[i] - np.arange(self.context - 1, -1, -1)  # t0 - context + 1 ... t0
        return np.stack([grid_values(self.view.series[n], taus) for n in self.names], axis=1)


class GridDataset(_Base):
    """x: [context, n_series] on the 1-min grid ending at t0 (forward-filled, availability-aware)."""

    def __getitem__(self, i: int) -> dict:
        return {"x": torch.from_numpy(self.grid(i)), **self._targets(i)}


class NativeDataset(_Base):
    """Observation lists. obs_t: minutes relative to t0 (in (-context, 0]); obs_s: series index."""

    def __getitem__(self, i: int) -> dict:
        t0 = self.t0[i]
        if self.view.ffill_1min:
            g = self.grid(i)
            n_t, n_s = g.shape
            obs_t = np.repeat(np.arange(-(n_t - 1), 1), n_s).astype(np.float32)
            obs_s = np.tile(np.arange(n_s), n_t)
            obs_v = g.reshape(-1)
            ok = ~np.isnan(obs_v)
            obs_t, obs_s, obs_v = obs_t[ok], obs_s[ok], obs_v[ok]
        else:
            ts, ss, vs = [], [], []
            for k, n in enumerate(self.names):
                o = self.view.series[n]
                w = window(o, t0, self.context)
                ts.append(o.t[w] - t0)
                vs.append(o.v[w])
                ss.append(np.full(w.stop - w.start, k))
            obs_t = np.concatenate(ts).astype(np.float32)
            obs_v = np.concatenate(vs).astype(np.float32)
            obs_s = np.concatenate(ss)
        return {"obs_t": torch.from_numpy(obs_t), "obs_v": torch.from_numpy(obs_v),
                "obs_s": torch.from_numpy(obs_s.astype(np.int64)), **self._targets(i)}


def collate_native(batch: list[dict]) -> dict:
    """Pad observation lists to the longest sample; obs_mask marks real observations."""
    n = max(len(b["obs_t"]) for b in batch)
    out = {}
    for key, fill in (("obs_t", 0.0), ("obs_v", 0.0), ("obs_s", 0)):
        out[key] = torch.stack([torch.nn.functional.pad(b[key], (0, n - len(b[key])), value=fill) for b in batch])
    out["obs_mask"] = torch.stack([torch.arange(n) < len(b["obs_t"]) for b in batch])
    for key in ("y", "y_mask", "p_clear", "t0"):
        out[key] = torch.stack([b[key] for b in batch])
    return out


def lag_features(view: View, t0: np.ndarray, rate_min: dict[str, int], context: int,
                 n_last: int = 3, windows: tuple[int, ...] = (5, 15, 30)) -> pd.DataFrame:
    """LightGBM features per sample: each series' last `n_last` available values at its native
    rate and their age (minutes before t0); for 1-min series also rolling mean and std over
    `windows` minutes ending at t0. Vectorised over all issue times."""
    feats = {}
    for name, o in view.series.items():
        k = np.searchsorted(o.avail, t0, side="right") - 1          # latest available observation
        for j in range(n_last):
            kj = k - j
            ok = kj >= 0
            v = np.where(ok, o.v[np.clip(kj, 0, None)], np.nan)
            feats[f"{name}_last{j + 1}"] = v
            if j == 0 and rate_min.get(name, 1) > 1:
                feats[f"{name}_age_min"] = np.where(ok, t0 - o.t[np.clip(kj, 0, None)], np.nan)
        if rate_min.get(name, 1) == 1:
            cs = np.concatenate([[0.0], np.cumsum(o.v, dtype=np.float64)])
            cs2 = np.concatenate([[0.0], np.cumsum(o.v.astype(np.float64) ** 2)])
            hi = k + 1
            for w in windows:
                lo = np.clip(hi - w, 0, None)
                n = hi - lo
                m = (cs[hi] - cs[lo]) / n
                var = np.maximum((cs2[hi] - cs2[lo]) / n - m ** 2, 0.0)
                feats[f"{name}_mean{w}"] = m
                feats[f"{name}_std{w}"] = np.sqrt(var)
    return pd.DataFrame(feats)
