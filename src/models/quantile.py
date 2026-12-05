"""Shared output head and loss for every trained model.

The head predicts, for each of the 60 horizons, the median of k* plus two positive offsets
(softplus), so the 10th, 50th and 90th percentiles can never cross. The loss is the pinball
loss averaged over the three quantiles and the unmasked target steps.

The head and the loss always run in float32, also under mixed precision: k* is near 1, where
float16 resolves only ~0.001 (1.6 MW at this plant) and bfloat16 only ~0.008.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

QUANTILES = (0.1, 0.5, 0.9)


class QuantileHead(nn.Module):
    """Linear map from a feature vector to (median, lower offset, upper offset) per horizon."""

    def __init__(self, in_features: int, horizon: int, dropout: float = 0.0, offset_init: float = 0.05):
        super().__init__()
        self.horizon = horizon
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(in_features, horizon * 3)
        with torch.no_grad():  # start with offsets of about `offset_init` (k* units)
            b = self.linear.bias.view(horizon, 3)
            b[:, 1:] = float(torch.log(torch.expm1(torch.tensor(offset_init))))

    def raw(self, z: Tensor) -> Tensor:
        """[B, F] -> [B, horizon, 3] unconstrained outputs (float32)."""
        with torch.autocast(z.device.type, enabled=False):
            return self.linear(self.dropout(z.float())).view(-1, self.horizon, 3)


def assemble(median: Tensor, raw_offsets: Tensor) -> Tensor:
    """median [B, H], raw_offsets [B, H, 2] -> quantiles [B, H, 3] (q10 <= q50 <= q90)."""
    off = F.softplus(raw_offsets)
    return torch.stack([median - off[..., 0], median, median + off[..., 1]], dim=-1)


def pinball_loss(q: Tensor, y: Tensor, mask: Tensor, quantiles=QUANTILES) -> Tensor:
    """Mean pinball loss over quantiles and unmasked steps. q [B, H, Q], y and mask [B, H]."""
    tau = torch.tensor(quantiles, dtype=q.dtype, device=q.device)
    e = y.unsqueeze(-1) - q
    loss = torch.maximum(tau * e, (tau - 1) * e).mean(-1)
    m = mask.to(loss.dtype)
    return (loss * m).sum() / m.sum().clamp_min(1.0)
