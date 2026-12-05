"""Grid reference models: iTransformer and PatchTST from PyOmniTS, with their
regression heads replaced by the shared quantile head (src/models/quantile.py).

Both read a [B, context, n_series] window of the 1-min grid (standardised inputs) and return
quantiles of k* [B, horizon, 3]. The PyOmniTS modules (embedding, encoder) are used unchanged;
only the output layer differs. Each keeps PyOmniTS's per-window input normalisation (the
"non-stationary" normalisation of its forecast()): the median is produced in the normalised
units of the k* channel and de-normalised with that window's mean and std, as the original
regression head is. The two quantile offsets are produced directly in k* units, so a flat
(clear-sky) window, whose std is ~0, can still have a prediction interval.

Inputs are standardised with the fold's statistics, so a k*-channel value z maps back to
k* = z * kstar_std + kstar_mean.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from src.models.quantile import QuantileHead, assemble

PYOMNITS = Path(__file__).resolve().parents[2] / "external" / "PyOmniTS"
if str(PYOMNITS) not in sys.path:
    sys.path.insert(0, str(PYOMNITS))


def _exp_configs(**kw) -> SimpleNamespace:
    """The subset of PyOmniTS ExpConfigs that iTransformer and PatchTST read."""
    base = dict(task_name="long_term_forecast", features="M", seq_len_max_irr=None, pred_len_max_irr=None,
                patch_len_max_irr=None, output_attention=False, embed="timeF", freq="t", factor=1,
                activation="gelu")
    base.update(kw)
    return SimpleNamespace(**base)


class _GridQuantileModel(nn.Module):
    def __init__(self, kstar_index: int, kstar_mean: float, kstar_std: float):
        super().__init__()
        self.k = kstar_index
        self.register_buffer("kstar_mean", torch.tensor(float(kstar_mean)))
        self.register_buffer("kstar_std", torch.tensor(float(kstar_std)))

    @staticmethod
    def _normalise(x: Tensor):
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        return x / stdev, means, stdev

    def _to_quantiles(self, raw: Tensor, means: Tensor, stdev: Tensor) -> Tensor:
        """raw [B, H, 3] float32 -> k* quantiles; de-normalise the median with the k* channel's stats."""
        mu = means[:, 0, self.k].float().unsqueeze(1)
        sd = stdev[:, 0, self.k].float().unsqueeze(1)
        median_z = raw[..., 0] * sd + mu
        median = median_z * self.kstar_std + self.kstar_mean
        return assemble(median, raw[..., 1:])


class ITransformerQ(_GridQuantileModel):
    """iTransformer: every input series is one token; the k* token's encoding feeds the head."""

    def __init__(self, n_series: int, context: int, horizon: int, kstar_index: int, kstar_mean: float,
                 kstar_std: float, d_model: int = 128, n_heads: int = 4, e_layers: int = 2, d_ff: int = 256,
                 dropout: float = 0.1):
        super().__init__(kstar_index, kstar_mean, kstar_std)
        from models.iTransformer import Model  # PyOmniTS

        cfg = _exp_configs(seq_len=context, pred_len=horizon, d_model=d_model, n_heads=n_heads, e_layers=e_layers,
                           d_ff=d_ff, dropout=dropout, enc_in=n_series)
        base = Model(cfg)
        self.enc_embedding = base.enc_embedding
        self.encoder = base.encoder
        self.head = QuantileHead(d_model, horizon)   # replaces base.projection (d_model -> pred_len)

    def forward(self, x: Tensor) -> Tensor:
        x, means, stdev = self._normalise(x)
        enc = self.enc_embedding(x, None)            # [B, N, d_model]; no calendar tokens
        enc, _ = self.encoder(enc, attn_mask=None)
        return self._to_quantiles(self.head.raw(enc[:, self.k]), means, stdev)


class PatchTSTQ(_GridQuantileModel):
    """PatchTST on the k* channel only (power history), patches of `patch_len` with stride patch_len // 2."""

    def __init__(self, context: int, horizon: int, kstar_mean: float, kstar_std: float, patch_len: int = 16,
                 d_model: int = 128, n_heads: int = 4, e_layers: int = 2, d_ff: int = 256, dropout: float = 0.1):
        super().__init__(0, kstar_mean, kstar_std)
        from models.PatchTST import Model  # PyOmniTS

        stride = max(1, patch_len // 2)
        cfg = _exp_configs(seq_len=context, pred_len=horizon, patch_len=patch_len, patch_stride=stride,
                           d_model=d_model, n_heads=n_heads, e_layers=e_layers, d_ff=d_ff, dropout=dropout, enc_in=1)
        base = Model(cfg)
        self.patch_embedding = base.patch_embedding
        self.encoder = base.encoder
        self.head = QuantileHead(base.head_nf, horizon, dropout=dropout)  # replaces base.head (FlattenHead)

    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[-1] == 1, "PatchTST is the power-history-only reference (regime power_only)"
        x, means, stdev = self._normalise(x)
        enc, n_vars = self.patch_embedding(x.permute(0, 2, 1))       # [B, patch_num, d_model]
        enc, _ = self.encoder(enc)
        return self._to_quantiles(self.head.raw(enc.flatten(1)), means, stdev)


MODELS = {"itransformer": ITransformerQ, "patchtst": PatchTSTQ}
