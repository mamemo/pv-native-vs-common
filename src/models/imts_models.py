"""Native-rate models: HyperIMTS and ReIMTS with a GraFITi backbone, from PyOmniTS.

The authors' modules run unchanged. Only their final layer changes: both models end in a linear map
from each node's representation to one value (HyperIMTS `hypergraph_decoder`, GraFITi `enc.output`).
It is replaced by `CaptureHead`, a linear map to (median, lower offset, upper offset) in float32.
CaptureHead stores the three numbers and hands the authors' code the median column, so their forward
pass, including its reshaping, runs exactly as before. The wrapper then picks out the forecast nodes.

Inputs (from src.data.fastgrid.NativeGrid): x [B, context, N] values at observation minutes, x_mask
[B, context, N] real observations. Times are positions in the input + forecast span scaled to [0, 1)
(minute index / (context + horizon)), as the bundled PyOmniTS datasets do.

Forecast targets: every one of the 60 k* horizons is marked as a target in the model input, so each
sample has exactly 60 target nodes, in time order. Horizons with the sun below the threshold are
dropped in the loss and the metrics only (the target mask), never in the input. Target values never
enter the models (they only reach PyOmniTS's returned "true" tensors); tests/test_phase6.py checks it.

Outputs: k* quantiles [B, horizon, 3]. The median is produced in the standardised units of the k*
input channel and mapped back with the fold's k* mean and std; offsets are in k* units (same
convention as src/models/grid_models.py).

ReIMTS recursion (time_len_list = [context + horizon] + patch_len_list): each level cuts every
sub-span into shorter ones, and the deepest level forecasts all 60 horizons once per deepest sub-span.
As in the authors' code, training uses the forecasts of every sub-span (forward(..., all_patches=True)
gives [B, n_patches, horizon, 3]); the forecast is the last sub-span's, which is what the authors'
test path returns. patch_len_list = [] is plain GraFITi (no multi-scale step).
With a 60-min forecast, the last deepest sub-span contains observations only if the deepest length is
between 90 and 119 min (a single level); [90] is the project setting (configs/reimts.yaml).

Temporal-support embedding (flag `use_support_emb`, default off). Every observation gets the
(sampling interval, averaging window) of its series in minutes, log-scaled (log(1 + min)), through a
two-layer network (2 -> support_hidden -> d_model, ReLU). The result is added to the observation's input
embedding before any message passing: to the output of the authors' observation encoder (HyperIMTS
`observation_node_encoder`, GraFITi `edge_init`, a Linear(2, d_model)), before its ReLU and the mask. In
ReIMTS each scale level has its own encoder and its own support network. The forecast nodes get the k*
series' support. Implementation:
  - `SupportLinear` replaces the observation encoder; it needs each flattened observation's series index,
    which a forward pre-hook on the authors' encoder computes with the encoder's own flattening (HyperIMTS
    passes it as `variable_indices_flattened`). The authors' code is unchanged.
  - The support values are a non-persistent buffer set from the data (`set_support`), so a trained model
    can be scored on another regime's inputs (E6: E4 inputs without retraining) with that regime's values.
  - The network's last layer starts at zero and is built after every other module, so at initialisation
    a model with the flag on gives exactly the forecasts of the same model with the flag off.
  - `support_emb_input: constant` is E6's negative control: the same network fed (0, 0) for every series,
    so the same parameters but no information.
With the flag off nothing is added and the model is the original (tests/test_phase6.py checks it).
Limitation (decided 2026-11-01): within one trained model each series keeps the same support, so
the embedding is a fixed per-series input that series identity could already represent.
"""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from src.models.grid_models import PYOMNITS  # noqa: F401  (puts PyOmniTS on sys.path)
from src.models.quantile import assemble

from utils.globals import logger as _pyomnits_logger  # noqa: E402  (PyOmniTS; logs every config overwrite at DEBUG)

_pyomnits_logger.setLevel("WARNING")


class CaptureHead(nn.Module):
    """Stand-in for a PyOmniTS final Linear(F, 1): computes 3 outputs in float32, keeps them in
    `self.last`, returns the first (median) column so the surrounding PyOmniTS code is unchanged."""

    def __init__(self, in_features: int, offset_init: float = 0.05):
        super().__init__()
        self.linear = nn.Linear(in_features, 3)
        with torch.no_grad():
            self.linear.bias[1:] = float(torch.log(torch.expm1(torch.tensor(offset_init))))
        self.last: Tensor | None = None

    def forward(self, z: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            out = self.linear(z.float())
        self.last = out
        return out[..., :1]


class SupportEmbedding(nn.Module):
    """log(1 + (interval, window) minutes) per series -> d_model vector per series."""

    def __init__(self, d_model: int, hidden: int = 32, constant: bool = False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, d_model))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.constant = constant

    def forward(self, support_log: Tensor) -> Tensor:            # [N_series, 2] -> [N_series, d_model]
        return self.net(torch.zeros_like(support_log) if self.constant else support_log)


class SupportLinear(nn.Module):
    """Stand-in for the authors' observation encoder Linear(2, d_model): base(z) + support embedding of each
    observation's series. `idx` ([B, N_OBS_MAX] series index per flattened observation) is set by a forward
    pre-hook on the encoder just before this layer runs."""

    def __init__(self, base: nn.Linear, emb: SupportEmbedding, owner: "_IMTSQuantileModel"):
        super().__init__()
        self.base, self.emb = base, emb
        self._owner = [owner]                                        # plain reference, not a submodule
        self.idx: Tensor | None = None

    def forward(self, z: Tensor) -> Tensor:
        out = self.base(z)
        e = self.emb(self._owner[0].support_log.to(out.dtype)).to(out.dtype)   # [N_series, d_model]
        idx, self.idx = self.idx, None
        assert idx is not None and idx.shape == z.shape[:2], "series index of the flattened observations missing"
        return out + e[idx.long()]


def _hyperimts_index_hook(layer: SupportLinear):
    def hook(module, args, kwargs):
        layer.idx = kwargs["variable_indices_flattened"]
    return hook


def _grafiti_index_hook(layer: SupportLinear):
    """GraFITi Encoder.forward(context_x, value, mask, ...): flatten the channel index exactly as it does."""
    def hook(module, args):
        value, mask = args[1], args[2]
        ch = torch.cumsum(torch.ones_like(value).to(torch.int64), dim=-1) - 1
        n_max = torch.max(mask.sum((1, 2))).to(torch.int64)
        layer.idx = module.pad_and_flatten(ch, mask.to(torch.bool), n_max)
    return hook


def _configs(**kw) -> SimpleNamespace:
    base = dict(task_name="short_term_forecast", features="M", seq_len_max_irr=None, pred_len_max_irr=None,
                patch_len_max_irr=None, n_classes=2)
    base.update(kw)
    return SimpleNamespace(**base)


class _IMTSQuantileModel(nn.Module):
    def __init__(self, n_series: int, context: int, horizon: int, kstar_index: int, kstar_mean: float,
                 kstar_std: float):
        super().__init__()
        self.n_series, self.context, self.horizon, self.k = n_series, context, horizon, kstar_index
        self.register_buffer("kstar_mean", torch.tensor(float(kstar_mean)))
        self.register_buffer("kstar_std", torch.tensor(float(kstar_std)))
        span = context + horizon
        self.register_buffer("x_mark", (torch.arange(context) / span).view(1, context, 1), persistent=False)
        self.register_buffer("y_mark", ((context + torch.arange(horizon)) / span).view(1, horizon, 1),
                             persistent=False)
        self.register_buffer("support_log", torch.zeros(n_series, 2), persistent=False)

    def set_support(self, support_min: Tensor) -> None:
        """(sampling interval, averaging window) per series, minutes [n_series, 2] (src.data.fastgrid.NativeGrid)."""
        assert support_min.shape == self.support_log.shape, "one (interval, window) pair per series"
        self.support_log.copy_(torch.log1p(support_min.to(self.support_log)))

    def _add_support_emb(self, encoders: list[tuple[nn.Module, str, object]], d_model: int, hidden: int,
                         constant: bool) -> None:
        """Replace each encoder's observation Linear by a SupportLinear (built last; see module docstring)."""
        self.support_embs = nn.ModuleList()
        for enc, attr, make_hook in encoders:
            emb = SupportEmbedding(d_model, hidden, constant)
            layer = SupportLinear(getattr(enc, attr), emb, self)
            setattr(enc, attr, layer)
            self.support_embs.append(emb)
            if make_hook is _hyperimts_index_hook:
                enc.register_forward_pre_hook(make_hook(layer), with_kwargs=True)
            else:
                enc.register_forward_pre_hook(make_hook(layer))

    def _inputs(self, x: Tensor, x_mask: Tensor) -> dict:
        B = x.shape[0]
        y = torch.zeros(B, self.horizon, self.n_series, dtype=x.dtype, device=x.device)
        y_mask = torch.zeros_like(y)
        y_mask[..., self.k] = 1.0
        return dict(x=x, x_mark=self.x_mark.expand(B, -1, -1).to(x.dtype), x_mask=x_mask.to(x.dtype), y=y,
                    y_mark=self.y_mark.expand(B, -1, -1).to(x.dtype), y_mask=y_mask)

    def _to_quantiles(self, raw: Tensor) -> Tensor:
        """raw [..., horizon, 3] float32 -> k* quantiles (median de-standardised, offsets in k*)."""
        median = raw[..., 0] * self.kstar_std + self.kstar_mean
        return assemble(median, raw[..., 1:])


class HyperIMTSQ(_IMTSQuantileModel):
    """HyperIMTS (hypergraph over observations, time steps and variables) with the quantile head."""

    def __init__(self, n_series: int, context: int, horizon: int, kstar_index: int, kstar_mean: float,
                 kstar_std: float, d_model: int = 128, n_layers: int = 2, n_heads: int = 4,
                 use_support_emb: bool = False, support_hidden: int = 32, support_emb_input: str = "real",
                 support: Tensor | None = None, obs_self_attention: bool = True):
        super().__init__(n_series, context, horizon, kstar_index, kstar_mean, kstar_std)
        from models.HyperIMTS import Model  # PyOmniTS

        cfg = _configs(seq_len=context, pred_len=horizon, enc_in=n_series, d_model=d_model, n_layers=n_layers,
                       n_heads=n_heads)
        self.base = Model(cfg)
        self.base.hypergraph_decoder = CaptureHead(3 * d_model)   # replaces nn.Linear(3 * d_model, 1)
        # obs_self_attention=False: the reduced form, without the observation-to-observation self-attention
        # (node_self_update), set from the start through PyOmniTS's own switch (oom_flag), which the module
        # otherwise sets when that step fails. Its weights stay in the model but receive no gradient.
        self.obs_self_attention = obs_self_attention
        if not obs_self_attention:
            self.base.hypergraph_learner.oom_flag = True
        if use_support_emb:
            assert support_emb_input in ("real", "constant")
            self._add_support_emb([(self.base.hypergraph_encoder, "observation_node_encoder", _hyperimts_index_hook)],
                                  d_model, support_hidden, support_emb_input == "constant")
        if support is not None:
            self.set_support(support)

    def forward(self, x: Tensor, x_mask: Tensor, all_patches: bool = False) -> Tensor:
        inp = self._inputs(x, x_mask)
        self.base(**inp, exp_stage="test")
        if self.obs_self_attention and self.base.hypergraph_learner.oom_flag:
            # PyOmniTS catches the error (usually CUDA out of memory) of the observation self-attention and
            # silently drops that step for the rest of the run; refuse, so the model stays the same everywhere
            raise RuntimeError("HyperIMTS fell back to its reduced form (observation self-attention failed, "
                               "usually CUDA out of memory); lower batch_size / eval_batch_size")
        out = self.base.hypergraph_decoder.last                       # [B, N_OBS_MAX, 3], time-major order
        # the same flattening HyperIMTS applies, on a map of the forecast nodes
        m = torch.cat([inp["x_mask"], inp["y_mask"]], dim=1)
        tgt = torch.cat([torch.zeros_like(inp["x_mask"]), inp["y_mask"]], dim=1)
        n_max = int(m.sum((1, 2)).max())
        tgt_flat = self.base.pad_and_flatten(tgt, m.bool(), n_max).bool()
        raw = out[tgt_flat].view(x.shape[0], self.horizon, 3)
        q = self._to_quantiles(raw)
        return q[:, None] if all_patches else q


@contextlib.contextmanager
def _grafiti_backbone_config(enc_in: int, d_model: int, n_layers: int, n_heads: int):
    """ReIMTS reads the backbone's defaults from configs/GraFITi/GraFITi/<dataset>.yaml relative to the
    working directory; provide it from a temporary directory while the model is built."""
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "configs" / "GraFITi" / "GraFITi" / "PV.yaml"
        p.parent.mkdir(parents=True)
        p.write_text(yaml.safe_dump(dict(task_name="short_term_forecast", features="M", enc_in=enc_in,
                                         d_model=d_model, n_layers=n_layers, n_heads=n_heads, n_classes=2,
                                         seq_len=0, pred_len=0, seq_len_max_irr=None, pred_len_max_irr=None,
                                         batch_size=32)))
        os.chdir(tmp)
        try:
            yield
        finally:
            os.chdir(cwd)


class ReIMTSQ(_IMTSQuantileModel):
    """ReIMTS (recursive multi-scale) with a GraFITi backbone and the quantile head."""

    def __init__(self, n_series: int, context: int, horizon: int, kstar_index: int, kstar_mean: float,
                 kstar_std: float, d_model: int = 128, n_layers: int = 2, n_heads: int = 4,
                 patch_len_list: list[int] | tuple[int, ...] = (90,), use_support_emb: bool = False,
                 support_hidden: int = 32, support_emb_input: str = "real", support: Tensor | None = None):
        super().__init__(n_series, context, horizon, kstar_index, kstar_mean, kstar_std)
        from models.ReIMTS import Model  # PyOmniTS

        patch_len_list = [int(p) for p in patch_len_list]
        cfg = _configs(seq_len=context, pred_len=horizon, enc_in=n_series, d_model=d_model, n_layers=n_layers,
                       n_heads=n_heads, patch_len=None, patch_len_list=patch_len_list, batch_size=32,
                       dataset_name="PV", ts_backbone_name="GraFITi", reimts_pad_time_emb=1,
                       ts_backbone_overwrite_config_list=["d_model", "n_layers", "n_heads"],
                       seq_len_max_irr=context, pred_len_max_irr=horizon)   # dense layout: every minute is a slot
        with _grafiti_backbone_config(n_series, d_model, n_layers, n_heads):
            self.base = Model(cfg)
        lens = [context + horizon] + patch_len_list
        self.n_patches = math.prod(math.ceil(lens[i] / lens[i + 1]) for i in range(len(lens) - 1))
        levels = [self.base]
        while hasattr(levels[-1], "next_model"):
            levels.append(levels[-1].next_model)
        self.head = CaptureHead(3 * d_model)
        levels[-1].backbone.enc.output = self.head                     # replaces nn.Linear(3 * d_model, 1)
        if use_support_emb:                                            # every scale level
            assert support_emb_input in ("real", "constant")
            self._add_support_emb([(lv.backbone.enc, "edge_init", _grafiti_index_hook) for lv in levels],
                                  d_model, support_hidden, support_emb_input == "constant")
        if support is not None:
            self.set_support(support)

    def forward(self, x: Tensor, x_mask: Tensor, all_patches: bool = False) -> Tensor:
        out = self.base(**self._inputs(x, x_mask), exp_stage="train")   # deepest level, every sub-span
        tgt = out["mask"].bool()                                         # [B * n_patches, N_OBS_MAX]
        raw = self.head.last[tgt].view(x.shape[0], self.n_patches, self.horizon, 3)
        q = self._to_quantiles(raw)
        return q if all_patches else q[:, -1]


MODELS = {"hyperimts": HyperIMTSQ, "reimts": ReIMTSQ}
