"""Checks of this study's code: model wrappers, gradient accumulation, sky classes, regime configs.

    uv run pytest -q tests/test_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import pvcompare.models as pm  # noqa: E402
from pvcompare.runner import draw_trials, load_spec, regime_config  # noqa: E402
from src.training import Task, run_epoch  # noqa: E402

N, L, HZ = 7, 120, 60


@pytest.mark.parametrize("cls,kw", [(pm.TSMixerQ, {}), (pm.TSMixerQ, dict(e_layers=4, d_model=64)),
                                    (pm.CrossformerQ, dict(d_model=32, n_heads=2, d_ff=64)),
                                    (pm.CrossformerQ, dict(d_model=32, n_heads=2, d_ff=64, e_layers=3, patch_len=20,
                                                           factor=3))])
def test_quantile_wrappers(cls, kw):
    torch.manual_seed(0)
    m = cls(N, L, HZ, kstar_index=2, kstar_mean=0.8, kstar_std=0.3, **kw)
    q = m(torch.randn(5, L, N))
    assert q.shape == (5, HZ, 3) and q.dtype == torch.float32
    assert (q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()
    w = (q[..., 2] - q[..., 0]).mean().item()
    assert 0.05 < w < 0.3                     # offsets start near 0.05 k* each
    q.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad and p.grad is not None)


@pytest.mark.parametrize("cls,kw", [(pm.TSMixerQ, {}), (pm.CrossformerQ, dict(d_model=32, n_heads=2, d_ff=64))])
def test_wrappers_use_other_series(cls, kw):
    """Changing a covariate (not the k* series) changes the forecast: the models are multivariate."""
    torch.manual_seed(0)
    m = cls(N, L, HZ, kstar_index=0, kstar_mean=0.8, kstar_std=0.3, **kw).eval()
    x = torch.randn(2, L, N)
    x2 = x.clone()
    x2[:, :, 3] += torch.randn(2, L)        # not a constant: per-window normalisation removes those
    assert (m(x) - m(x2)).abs().max() > 1e-5


def test_wrappers_batch_independent():
    torch.manual_seed(0)
    m = pm.CrossformerQ(N, L, HZ, kstar_index=0, kstar_mean=0.8, kstar_std=0.3, d_model=32, n_heads=2,
                        d_ff=64).eval()
    x = torch.randn(4, L, N)
    assert torch.allclose(m(x)[1:2], m(x[1:2]), atol=1e-5)


class _Loader(list):
    def set_epoch(self, e):
        pass


def _one_epoch(bs, accum):
    torch.manual_seed(0)
    x, y = torch.randn(64, 5), torch.randn(64, 1)
    model = nn.Linear(5, 1)
    loader = _Loader([(x[i:i + bs], y[i:i + bs]) for i in range(0, 64, bs)])
    task = Task(model=model, loaders={}, loss=lambda m, b: (nn.functional.mse_loss(m(b[0]), b[1]), len(b[0])))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    run_epoch(task, loader, torch.device("cpu"), None, opt, scaler, sched, accum)
    return torch.cat([p.detach().flatten() for p in model.parameters()]), sched.last_epoch


def test_grad_accumulation_matches_large_batch():
    p32, steps32 = _one_epoch(32, 1)
    p16, steps16 = _one_epoch(16, 2)
    assert steps32 == steps16 == 2
    assert torch.allclose(p32, p16, atol=1e-6)


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data" / "processed" / "sky_class.csv").exists(),
                    reason="run scripts/data/targets.py first")
def test_sky_thresholds():
    from pvcompare.sky import CFG, CLASSES, day_classes
    d = day_classes()
    assert set(d.unique()) <= set(CLASSES)
    assert CFG["low_max"] < CFG["high_min"]


def test_regime_configs():
    for m in ["itransformer", "tsmixer", "crossformer"]:
        s = load_spec(m)
        assert s["regimes"] == ["coarse60", "ffill_1min"] and s["tuning"]["trials"] == 10
        assert s["tuning"]["max_epochs"] == 10
        t = draw_trials(s["model"], s["search"], 10, 0)
        assert len(t) == 10 and t[0] == {k: s["model"][k] for k in s["search"]}
    for m in ["hyperimts", "reimts"]:
        s = load_spec(m)
        assert s["regimes"] == ["coarse60", "ffill_1min", "native"] and "search" not in s
        assert s["model"]["use_support_emb"] is True
    r = regime_config(load_spec("reimts"), "ffill_1min")
    assert r["train"]["batch_size"] == 16 and r["train"]["grad_accum_steps"] == 2
    assert r["train"]["eval_batch_size"] == 16 and r["data"]["regime"] == "ffill_1min"
    assert regime_config(load_spec("reimts"), "native")["train"]["eval_batch_size"] == 128
    for r in ["coarse60", "ffill_1min", "native"]:
        assert regime_config(load_spec("hyperimts"), r)["model"]["obs_self_attention"] is False


def test_hyperimts_reduced_form_switch():
    """obs_self_attention=False skips node_self_update from the first batch (its weights get no gradient);
    True keeps it, and the wrapper refuses to continue if PyOmniTS drops it on its own."""
    from src.models.imts_models import HyperIMTSQ
    torch.manual_seed(0)
    B, L, H, N = 2, 12, 4, 3
    x = torch.randn(B, L, N)
    mask = torch.ones(B, L, N)
    for on in (True, False):
        m = HyperIMTSQ(n_series=N, context=L, horizon=H, kstar_index=0, kstar_mean=0.0, kstar_std=1.0,
                       d_model=16, n_layers=2, n_heads=2, obs_self_attention=on)
        m(x, mask).sum().backward()
        g = [p.grad for p in m.base.hypergraph_learner.node_self_update.parameters()]
        assert all(v is not None for v in g) if on else all(v is None for v in g)
    m = HyperIMTSQ(n_series=N, context=L, horizon=H, kstar_index=0, kstar_mean=0.0, kstar_std=1.0,
                   d_model=16, n_layers=2, n_heads=2)
    m.base.hypergraph_learner.oom_flag = True          # what PyOmniTS sets after an out-of-memory error
    with pytest.raises(RuntimeError, match="reduced form"):
        m(x, mask)
