"""TSMixer and Crossformer from PyOmniTS with the shared quantile output (src/models/quantile.py).

Both read a [B, context, n_series] window of the 1-min grid (standardised inputs; every series is an input,
so power is forecast from its own history and every covariate) and return k* quantiles [B, horizon, 3].
As for iTransformer (src/models/grid_models.py), the authors' modules are used unchanged except the
output layer, the input window is normalised per window and series (the median is produced in the
normalised units of the k* series and mapped back), and the two quantile offsets are in k* units.

TSMixer: the residual mixing blocks (time mixing, then channel mixing) are the authors'. Their output
layer, a linear map from the 120 context steps to the horizon applied to each series, is replaced by the
quantile head on the k* series' mixed sequence (120 values -> 60 x 3).

Crossformer: embedding, two-stage-attention encoder and decoder are the authors'. Each decoder layer ends
in a linear map from d_model to `patch_len` values per output segment, and the layers' outputs are summed.
That map is widened to `patch_len` x 3 (median and two offsets per step), run in float32; the summed
output of the k* series gives the quantiles. The authors keep the last `horizon` steps of the padded
output; so does this wrapper.
"""

from __future__ import annotations

import pvcompare  # noqa: F401  (sys.path)

from math import ceil

import torch
from einops import rearrange, repeat
from torch import Tensor, nn

from src.models import grid_models
from src.models.grid_models import _exp_configs, _GridQuantileModel
from src.models.quantile import QuantileHead, assemble


class TSMixerQ(_GridQuantileModel):
    def __init__(self, n_series: int, context: int, horizon: int, kstar_index: int, kstar_mean: float,
                 kstar_std: float, d_model: int = 256, e_layers: int = 2, dropout: float = 0.05):
        super().__init__(kstar_index, kstar_mean, kstar_std)
        from models.TSMixer import Model  # PyOmniTS

        cfg = _exp_configs(seq_len=context, pred_len=horizon, d_model=d_model, e_layers=e_layers,
                           dropout=dropout, enc_in=n_series)
        base = Model(cfg)
        self.blocks = base.model                     # ResBlocks (time mixing + channel mixing)
        self.head = QuantileHead(context, horizon)   # replaces base.projection (seq_len -> pred_len)

    def forward(self, x: Tensor) -> Tensor:
        x, means, stdev = self._normalise(x)
        for block in self.blocks:
            x = block(x)                             # [B, L, N]
        return self._to_quantiles(self.head.raw(x[:, :, self.k]), means, stdev)


class _QuantilePred(nn.Module):
    """Decoder-layer output map d_model -> patch_len x 3, in float32 (replaces DecoderLayer.linear_pred)."""

    def __init__(self, d_model: int, patch_len: int, offset_bias: float):
        super().__init__()
        self.linear = nn.Linear(d_model, patch_len * 3)
        with torch.no_grad():
            self.linear.bias.view(patch_len, 3)[:, 1:] = offset_bias

    def forward(self, z: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            return self.linear(z.float())


class CrossformerQ(_GridQuantileModel):
    def __init__(self, n_series: int, context: int, horizon: int, kstar_index: int, kstar_mean: float,
                 kstar_std: float, d_model: int = 512, n_heads: int = 8, e_layers: int = 2, d_ff: int = 2048,
                 patch_len: int = 12, factor: int = 1, dropout: float = 0.05):
        super().__init__(kstar_index, kstar_mean, kstar_std)
        from models.Crossformer import Model  # PyOmniTS

        cfg = _exp_configs(seq_len=context, pred_len=horizon, d_model=d_model, n_heads=n_heads, e_layers=e_layers,
                           d_ff=d_ff, patch_len=patch_len, factor=factor, dropout=dropout, enc_in=n_series,
                           label_len=0)
        base = Model(cfg)
        self.horizon, self.patch_len = horizon, patch_len
        self.enc_value_embedding = base.enc_value_embedding
        self.enc_pos_embedding = base.enc_pos_embedding
        self.pre_norm = base.pre_norm
        self.encoder = base.encoder
        self.dec_pos_embedding = base.dec_pos_embedding
        self.decoder = base.decoder
        # the layers' offsets are summed: start each at 1/n of softplus^-1(0.05), so the sum gives ~0.05 k*
        n_dec = len(self.decoder.decode_layers)
        ob = float(torch.log(torch.expm1(torch.tensor(0.05)))) / n_dec
        for layer in self.decoder.decode_layers:
            layer.linear_pred = _QuantilePred(d_model, patch_len, ob)
        self.pad_out_len = ceil(horizon / patch_len) * patch_len

    def forward(self, x: Tensor) -> Tensor:
        x, means, stdev = self._normalise(x)
        # Model.forecast (authors), with the decoder's sum kept per quantile
        z, n_vars = self.enc_value_embedding(x.permute(0, 2, 1))
        z = rearrange(z, "(b d) seg_num d_model -> b d seg_num d_model", d=n_vars)
        z = self.pre_norm(z + self.enc_pos_embedding)
        enc_out, _ = self.encoder(z)
        dec = repeat(self.dec_pos_embedding, "b ts_d l d -> (repeat b) ts_d l d", repeat=x.shape[0])
        total = None
        for i, layer in enumerate(self.decoder.decode_layers):
            dec, pred = layer(dec, enc_out[i])           # pred [B, n_vars * out_seg, patch_len * 3]
            total = pred if total is None else total + pred
        total = rearrange(total, "b (d s) (l q) -> b d (s l) q", d=n_vars, l=self.patch_len, q=3)
        raw = total[:, self.k, -self.horizon:]           # [B, horizon, 3], float32
        mu = means[:, 0, self.k].float().unsqueeze(1)
        sd = stdev[:, 0, self.k].float().unsqueeze(1)
        median = (raw[..., 0] * sd + mu) * self.kstar_std + self.kstar_mean
        return assemble(median, raw[..., 1:])


grid_models.MODELS.update({"tsmixer": TSMixerQ, "crossformer": CrossformerQ})
MODELS = grid_models.MODELS
