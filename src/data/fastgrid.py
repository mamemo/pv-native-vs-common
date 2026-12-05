"""Fast GPU batches: 1-min grid (iTransformer, PatchTST) and native-rate windows (HyperIMTS, ReIMTS).

`GridDataset` (src/data/datasets.py) builds each sample's [context, n_series] window in Python.
The target series is a complete 1-min grid, so the same windows can be cut from one dense
matrix holding, for every minute of the data period, the latest available value of every
series (exactly the GridDataset rule). The matrix (~170 MB for 32 series) lives on the GPU and
a batch is a single gather. tests/test_phase5.py checks that both give identical windows.

`NativeGrid` gives the native-rate models the same windows as `NativeDataset`, in the dense
"values + mask" layout PyOmniTS expects: x [B, context, n_series] holds each observation at its own
timestamp (every timestamp is a whole minute in every regime) and x_mask marks real observations that
are available at t0 (t0 - context < t <= t0 and avail <= t0). Regimes with ffill_1min give the
forward-filled grid with a full mask. tests/test_phase6.py checks it against NativeDataset.

`BlockLoader` iterates over the issue times of one block. The training block rotates through
issue-time offsets (every `stride`-th minute, offset = epoch % stride), as GridDataset does;
validation and test use every minute. The test block is locked unless final_test is set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.datasets import grid_values
from src.data.store import Store, View
from src.utils.repro import check_split_access


class DenseGrid:
    def __init__(self, store: Store, view: View, project: dict, device: torch.device):
        self.names = view.names
        self.context = project["context_min"]
        self.horizon = project["horizon_min"]
        self.minutes = store.target_t
        assert np.all(np.diff(self.minutes) == 1), "target series must be a complete 1-min grid"
        x = np.stack([grid_values(view.series[n], self.minutes) for n in self.names], axis=1)
        x = np.nan_to_num(x, nan=0.0)   # only before a series' first observation (not in any sample)
        self.device = device
        self.x = torch.from_numpy(x.astype(np.float32)).to(device)
        self.kstar = torch.from_numpy(store.kstar).to(device)
        self.mask = torch.from_numpy(store.elevation > project["solar_elevation_threshold_deg"]).to(device)
        self.p_clear = torch.from_numpy(store.p_clear).to(device)
        self._past = torch.arange(-self.context + 1, 1, device=device)
        self._future = torch.arange(1, self.horizon + 1, device=device)

    def positions(self, t0: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.minutes, t0)
        assert np.array_equal(self.minutes[pos], t0)
        return pos

    def batch(self, pos: torch.Tensor) -> dict:
        """pos: [B] positions of the issue times in the minute grid."""
        past = pos[:, None] + self._past
        fut = pos[:, None] + self._future
        return {"x": self.x[past], "y": self.kstar[fut], "y_mask": self.mask[fut], "p_clear": self.p_clear[fut]}


class BlockLoader:
    def __init__(self, grid: DenseGrid, index: pd.DataFrame, block: str, batch_size: int, stride: int,
                 shuffle: bool, seed: int, final_test: bool = False):
        check_split_access(block, final_test)
        self.grid = grid
        self.block = block
        self.t0_all = index.loc[index.block == block, "t0"].to_numpy(np.int64)
        self.stride = stride if block == "train" else 1
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        t0 = self.t0_all if self.stride == 1 else self.t0_all[self.t0_all % self.stride == epoch % self.stride]
        self.t0 = t0
        self.pos = torch.from_numpy(self.grid.positions(t0)).to(self.grid.device)

    def __len__(self) -> int:
        return (len(self.t0) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        pos = self.pos
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
            pos = pos[torch.randperm(len(pos), generator=g).to(pos.device)]
        for i in range(0, len(pos), self.batch_size):
            yield self.grid.batch(pos[i:i + self.batch_size])


class NativeGrid:
    """Native-rate windows as dense values + mask (see module docstring). Same batch() interface as DenseGrid."""

    NO_OBS = np.iinfo(np.int32).max

    def __init__(self, store: Store, view: View, project: dict, device: torch.device):
        self.names = view.names
        # (sampling interval, averaging window) per series in minutes, for use_support_emb
        self.support = torch.tensor([view.support[n] for n in self.names], dtype=torch.float32)
        self.context = project["context_min"]
        self.horizon = project["horizon_min"]
        self.minutes = store.target_t
        assert np.all(np.diff(self.minutes) == 1), "target series must be a complete 1-min grid"
        self.ffill = view.ffill_1min
        m0, n_min = int(self.minutes[0]), len(self.minutes)
        x = np.zeros((n_min, len(self.names)), np.float32)
        avail = np.full((n_min, len(self.names)), self.NO_OBS, np.int32)   # minutes since m0
        for k, n in enumerate(self.names):
            o = view.series[n]
            if self.ffill:
                g = grid_values(o, self.minutes)
                ok = ~np.isnan(g)
                x[ok, k] = g[ok]
                avail[ok, k] = 0                                         # the grid value at tau is available at tau
                continue
            pos = o.t - m0
            inside = (pos >= 0) & (pos < n_min)
            assert len(np.unique(pos[inside])) == inside.sum(), f"{n}: two observations share a minute"
            x[pos[inside], k] = o.v[inside]
            avail[pos[inside], k] = (o.avail[inside] - m0).astype(np.int32)
        self.device = device
        self.x = torch.from_numpy(x).to(device)
        self.avail = torch.from_numpy(avail).to(device)
        self.kstar = torch.from_numpy(store.kstar).to(device)
        self.mask = torch.from_numpy(store.elevation > project["solar_elevation_threshold_deg"]).to(device)
        self.p_clear = torch.from_numpy(store.p_clear).to(device)
        self._past = torch.arange(-self.context + 1, 1, device=device)
        self._future = torch.arange(1, self.horizon + 1, device=device)

    positions = DenseGrid.positions

    def batch(self, pos: torch.Tensor) -> dict:
        """pos: [B] positions of the issue times in the minute grid (= t0 in minutes since the grid start)."""
        past = pos[:, None] + self._past
        fut = pos[:, None] + self._future
        if self.ffill:
            x_mask = self.avail[past] != self.NO_OBS
        else:
            x_mask = self.avail[past] <= pos[:, None, None].to(torch.int32)
        return {"x": self.x[past] * x_mask, "x_mask": x_mask, "y": self.kstar[fut], "y_mask": self.mask[fut],
                "p_clear": self.p_clear[fut]}
