"""Native-rate models: native-rate batches = NativeDataset, native-rate model wrappers. Synthetic sample."""

import numpy as np
import pytest
import torch

from src.data.datasets import NativeDataset
from src.data.fastgrid import BlockLoader, NativeGrid
from tests.test_samples import PROJECT, synthetic  # noqa: F401  (fixture)

CPU = torch.device("cpu")


@pytest.mark.parametrize("regime", ["native", "coarse60", "e4b_irbt_to_60", "e10_drop_merra", "ffill_1min"])
def test_native_grid_matches_native_dataset(synthetic, regime):
    s, idx = synthetic["store"], synthetic["index"]
    view = s.view(regime)
    ref = NativeDataset(s, view, idx, PROJECT, "val")
    grid = NativeGrid(s, view, PROJECT, CPU)
    ld = BlockLoader(grid, idx, "val", batch_size=len(ref), stride=5, shuffle=False, seed=0)
    batch = next(iter(ld))
    ctx = PROJECT["context_min"]
    for i in np.random.default_rng(0).choice(len(ref), 40, replace=False):
        r = ref[int(i)]
        want = sorted(zip(r["obs_t"].numpy().astype(int).tolist(), r["obs_s"].numpy().tolist(),
                          r["obs_v"].numpy().tolist()))
        m = batch["x_mask"][i].numpy()
        tt, ss = np.nonzero(m)
        got = sorted(zip((tt - (ctx - 1)).tolist(), ss.tolist(), batch["x"][i].numpy()[tt, ss].tolist()))
        assert got == want, f"sample {i}"
        assert np.all(batch["x"][i].numpy()[~m] == 0), "unobserved entries are zero"
        assert np.array_equal(r["y"].numpy(), batch["y"][i].numpy())
        assert np.array_equal(r["y_mask"].numpy(), batch["y_mask"][i].numpy())


def test_native_grid_respects_availability(synthetic):
    """MERRA-2 hourly values are stamped inside their hour but usable only at its end."""
    s, idx = synthetic["store"], synthetic["index"]
    view = s.view("native")
    lagged = [k for k, n in enumerate(view.names) if np.any(view.series[n].avail > view.series[n].t)]
    assert lagged, "the sample has series whose values become available after their timestamp"
    grid = NativeGrid(s, view, PROJECT, CPU)
    ld = BlockLoader(grid, idx, "val", batch_size=4096, stride=5, shuffle=False, seed=0)
    b = next(iter(ld))
    t0 = torch.from_numpy(ld.t0[: len(b["x"])] - grid.minutes[0])
    taus = t0[:, None] + grid._past                                         # [B, context] minute positions
    av = grid.avail[taus][..., lagged].long()
    observed = av != NativeGrid.NO_OBS
    assert torch.equal(b["x_mask"][..., lagged], observed & (av <= t0[:, None, None]))
    assert (observed & ~b["x_mask"][..., lagged]).any(), "some stamped-but-unavailable values are hidden"


# --------------------------------------------------------------------------------------
# Native-rate model wrappers (src/models/imts_models.py)
# --------------------------------------------------------------------------------------

def _models():
    from src.models.imts_models import HyperIMTSQ, ReIMTSQ
    kw = dict(n_series=5, context=120, horizon=60, kstar_index=0, kstar_mean=0.8, kstar_std=0.3,
              d_model=16, n_layers=1, n_heads=2)
    return {"hyperimts": HyperIMTSQ(**kw), "reimts": ReIMTSQ(**kw, patch_len_list=[90]),
            "reimts_2lvl": ReIMTSQ(**kw, patch_len_list=[60, 30]),
            "grafiti": ReIMTSQ(**kw, patch_len_list=[])}


def _window(seed=0, b=3):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(b, 120, 5, generator=g) < 0.2
    m[..., 0] = True                                   # power every minute
    m[:, ::30, 3] = True                               # a 30-min series
    return torch.randn(b, 120, 5, generator=g) * m, m


@pytest.mark.parametrize("name,patches", [("hyperimts", 1), ("reimts", 2), ("reimts_2lvl", 6), ("grafiti", 1)])
def test_imts_shapes_quantile_order_and_patches(name, patches):
    torch.manual_seed(0)
    mod = _models()[name].eval()
    x, m = _window()
    q = mod(x, m)
    assert q.shape == (3, 60, 3)
    assert (q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()
    qa = mod(x, m, all_patches=True)
    assert qa.shape == (3, patches, 60, 3)
    assert torch.allclose(qa[:, -1], q), "the forecast is the last sub-span's"


@pytest.mark.parametrize("name", ["hyperimts", "reimts", "reimts_2lvl", "grafiti"])
def test_imts_ignores_unobserved_values_but_uses_observed_ones(name):
    torch.manual_seed(0)
    mod = _models()[name].eval()
    x, m = _window()
    q = mod(x, m)
    noise = torch.randn_like(x) * 5
    assert torch.allclose(mod(x + noise * ~m, m), q, atol=1e-5), "values behind the mask must not matter"
    x2 = x.clone()
    x2[..., 0] += 3.0                                  # shift the power history
    assert (mod(x2, m) - q).abs().max() > 1e-4


def test_imts_samples_are_independent():
    """A sample's forecast does not depend on the other samples in the batch (padding, flattening)."""
    torch.manual_seed(0)
    for mod in _models().values():
        mod.eval()
        x, m = _window(b=4)
        full = mod(x, m)
        assert torch.allclose(mod(x[1:2], m[1:2]), full[1:2], atol=1e-5)


# --------------------------------------------------------------------------------------
# Temporal-support embedding
# --------------------------------------------------------------------------------------

def test_store_support_values_per_regime(synthetic):
    s = synthetic["store"]
    nat, c60, ff = s.view("native").support, s.view("coarse60").support, s.view("ffill_1min").support
    assert nat["active_power"] == nat["poa_irrad"] == (1, 0)
    assert nat["IRBT_K"] == (30, 0) and nat["CLDTOT"] == (60, 60)
    assert c60["poa_irrad"] == c60["IRBT_K"] == (60, 60) and c60["active_power"] == (1, 0)
    assert c60["CLDTOT"] == (60, 60)
    assert ff["IRBT_K"] == (1, 0) and ff["CLDTOT"] == (1, 60)
    grid = NativeGrid(s, s.view("coarse60"), PROJECT, CPU)
    assert grid.support.shape == (len(grid.names), 2)
    assert grid.support[grid.names.index("IRBT_K")].tolist() == [60.0, 60.0]


_SUPPORT = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [30.0, 0.0], [60.0, 60.0]])


def _support_models(**extra):
    from src.models.imts_models import HyperIMTSQ, ReIMTSQ
    kw = dict(n_series=5, context=120, horizon=60, kstar_index=0, kstar_mean=0.8, kstar_std=0.3,
              d_model=16, n_layers=2, n_heads=2, support=_SUPPORT, **extra)   # GraFITi: 1 layer is univariate
    out = {}
    for name, cls, pl in [("hyperimts", HyperIMTSQ, None), ("reimts", ReIMTSQ, [90]),
                          ("reimts_2lvl", ReIMTSQ, [60, 30]), ("grafiti", ReIMTSQ, [])]:
        torch.manual_seed(0)
        out[name] = cls(**kw) if pl is None else cls(**kw, patch_len_list=pl)
    return out


LEVELS = {"hyperimts": 1, "reimts": 2, "reimts_2lvl": 3, "grafiti": 1}


def test_support_emb_off_is_the_original_model():
    off, on = _support_models(), _support_models(use_support_emb=True)
    for name in off:
        assert not any("support" in k for k in off[name].state_dict()), "flag off adds nothing"
        n_off = sum(p.numel() for p in off[name].parameters())
        n_on = sum(p.numel() for p in on[name].parameters())
        h, d = 32, 16
        assert n_on - n_off == LEVELS[name] * ((2 * h + h) + (h * d + d)), name   # one network per scale


def test_support_emb_starts_as_the_original_forecast():
    off, on = _support_models(), _support_models(use_support_emb=True)
    x, m = _window()
    for name in off:
        on[name].eval(), off[name].eval()
        assert torch.equal(on[name](x, m), off[name](x, m)), name
        assert torch.equal(on[name](x, m, all_patches=True), off[name](x, m, all_patches=True)), name


def _perturb(mod):
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for emb in mod.support_embs:
            for p in emb.parameters():
                p.copy_(torch.randn(p.shape, generator=g))


@pytest.mark.parametrize("name", ["hyperimts", "reimts", "reimts_2lvl", "grafiti"])
def test_support_emb_reaches_the_observations_of_its_series(name):
    mod = _support_models(use_support_emb=True)[name].eval()
    _perturb(mod)
    x, m = _window()
    m[..., 4] = False                                  # series 4 has no observation in these windows
    x = x * m
    q = mod(x, m)
    sup = _SUPPORT.clone()
    sup[4] = torch.tensor([5.0, 5.0])
    mod.set_support(sup)
    assert torch.allclose(mod(x, m), q, atol=1e-6), "an unobserved series' support must not matter"
    sup[3] = torch.tensor([60.0, 60.0])                # the 30-min series, observed
    mod.set_support(sup)
    assert (mod(x, m) - q).abs().max() > 1e-4, "an observed series' support must matter"
    q2 = mod(x, m)
    mod.set_support(_SUPPORT)
    assert torch.allclose(mod(x, m), q, atol=1e-6)
    assert not torch.allclose(q2, q)


def test_support_emb_constant_control_ignores_support():
    mods = _support_models(use_support_emb=True, support_emb_input="constant")
    x, m = _window()
    for name, mod in mods.items():
        mod.eval()
        _perturb(mod)
        q = mod(x, m)
        mod.set_support(_SUPPORT * 7 + 3)
        assert torch.allclose(mod(x, m), q, atol=1e-6), name


def test_support_emb_samples_are_independent_and_train():
    for name, mod in _support_models(use_support_emb=True).items():
        mod.eval()
        _perturb(mod)
        x, m = _window(b=4)
        assert torch.allclose(mod(x[1:2], m[1:2]), mod(x, m)[1:2], atol=1e-5), name
        mod.train()
        mod.zero_grad()
        mod(x, m, all_patches=True).sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.support_embs.parameters()), name


def test_grafiti_needs_two_layers_to_see_other_series():
    """GraFITi with one layer forecasts k* from k* history only: a forecast node reads its own time node
    (forecast minutes hold no other observation) and the k* channel node (k* edges only). From two layers
    on, other series reach it through the time nodes. HyperIMTS mixes series within one layer."""
    from src.models.imts_models import HyperIMTSQ, ReIMTSQ
    kw = dict(n_series=5, context=120, horizon=60, kstar_index=0, kstar_mean=0.8, kstar_std=0.3, d_model=16,
              n_heads=2)
    x, m = _window()
    x2 = x.clone()
    x2[..., 3] += 3.0 * m[..., 3]
    for layers, sees in [(1, False), (2, True)]:
        for pl in ([], [90]):
            torch.manual_seed(0)
            mod = ReIMTSQ(**kw, n_layers=layers, patch_len_list=pl).eval()
            assert ((mod(x2, m) - mod(x, m)).abs().max() > 1e-6) == sees, (layers, pl)
    torch.manual_seed(0)
    mod = HyperIMTSQ(**kw, n_layers=1).eval()
    assert (mod(x2, m) - mod(x, m)).abs().max() > 1e-6
