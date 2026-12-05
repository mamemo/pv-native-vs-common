"""Grid models: fast grid = GridDataset, quantile head and loss, grid models, smart persistence,
metrics. Run on the synthetic sample (tests/conftest.py builds it when missing)."""

import numpy as np
import pytest
import torch

from src.data.datasets import GridDataset
from src.data.fastgrid import BlockLoader, DenseGrid
from src.eval.metrics import score, target_arrays
from src.models import persistence as sp
from src.models.grid_models import ITransformerQ, PatchTSTQ
from src.models.quantile import QuantileHead, assemble, pinball_loss
from tests.test_samples import CTX, HOR, PROJECT, THR, synthetic  # noqa: F401  (fixture)

CPU = torch.device("cpu")


@pytest.mark.parametrize("regime", ["ffill_1min", "power_only", "coarse60"])
def test_dense_grid_matches_grid_dataset(synthetic, regime):
    s, idx = synthetic["store"], synthetic["index"]
    view = s.view(regime)
    ref = GridDataset(s, view, idx, PROJECT, "val")
    grid = DenseGrid(s, view, PROJECT, CPU)
    ld = BlockLoader(grid, idx, "val", batch_size=len(ref), stride=5, shuffle=False, seed=0)
    batch = next(iter(ld))
    for i in np.random.default_rng(0).choice(len(ref), 30, replace=False):
        r = ref[int(i)]
        assert np.array_equal(np.nan_to_num(r["x"].numpy()), batch["x"][i].numpy())
        assert np.array_equal(r["y"].numpy(), batch["y"][i].numpy())
        assert np.array_equal(r["y_mask"].numpy(), batch["y_mask"][i].numpy())


def test_block_loader_rotates_and_locks_test(synthetic):
    s, idx = synthetic["store"], synthetic["index"]
    grid = DenseGrid(s, s.view("power_only"), PROJECT, CPU)
    ld = BlockLoader(grid, idx, "train", 32, stride=5, shuffle=True, seed=0)
    seen = set()
    for e in range(5):
        ld.set_epoch(e)
        assert (ld.t0 % 5 == e % 5).all()
        seen |= set(ld.t0.tolist())
    assert seen == set(ld.t0_all.tolist())
    a = torch.cat([b["y"] for b in ld])
    b = torch.cat([b["y"] for b in ld])
    assert torch.equal(a, b), "shuffling is deterministic for a given seed and epoch"
    with pytest.raises(PermissionError):
        BlockLoader(grid, idx, "test", 32, 5, False, 0, final_test=False)


def test_quantiles_never_cross_and_pinball_matches_formula():
    torch.manual_seed(0)
    head = QuantileHead(8, HOR)
    raw = head.raw(torch.randn(16, 8) * 10)
    q = assemble(raw[..., 0], raw[..., 1:])
    assert (q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()
    y = torch.randn(16, HOR)
    mask = torch.rand(16, HOR) > 0.3
    tau = torch.tensor([0.1, 0.5, 0.9])
    e = y[..., None] - q
    manual = torch.where(e >= 0, tau * e, (tau - 1) * e).mean(-1)[mask].mean()
    assert torch.allclose(pinball_loss(q, y, mask), manual, atol=1e-6)
    y2 = y.clone()
    y2[~mask] = 1e6                       # masked steps never enter the loss
    assert torch.allclose(pinball_loss(q, y2, mask), manual, atol=1e-6)


def test_grid_models_shapes_and_gradients():
    x = torch.randn(4, CTX, 5)
    m = ITransformerQ(n_series=5, context=CTX, horizon=HOR, kstar_index=0, kstar_mean=1.0, kstar_std=0.25,
                      d_model=32, n_heads=2, e_layers=1, d_ff=32)
    q = m(x)
    assert q.shape == (4, HOR, 3) and q.dtype == torch.float32
    q.sum().backward()
    for pl in (8, 12, 16):
        p = PatchTSTQ(context=CTX, horizon=HOR, kstar_mean=1.0, kstar_std=0.25, patch_len=pl, d_model=32,
                      n_heads=2, e_layers=1, d_ff=32)
        assert p(x[..., :1]).shape == (4, HOR, 3)


def test_itransformer_uses_only_past_of_its_window():
    """Changing inputs of other samples in the batch does not change a sample's forecast (no leakage
    across the batch); eval mode is deterministic."""
    torch.manual_seed(0)
    m = ITransformerQ(n_series=3, context=CTX, horizon=HOR, kstar_index=0, kstar_mean=1.0, kstar_std=0.25,
                      d_model=32, n_heads=2, e_layers=1, d_ff=32).eval()
    x = torch.randn(3, CTX, 3)
    a = m(x)[0]
    x[1:] = torch.randn(2, CTX, 3)
    assert torch.allclose(a, m(x)[0], atol=1e-5)


def test_smart_persistence(synthetic):
    s, idx = synthetic["store"], synthetic["index"]
    t0 = idx.loc[idx.block == "val", "t0"].to_numpy()
    est = sp.kstar_estimates(s, t0)
    pos = np.searchsorted(s.target_t, t0)
    assert np.allclose(est["last"], s.kstar[pos])
    assert np.allclose(est["mean15"], np.array([s.kstar[p - 14:p + 1].mean() for p in pos]), atol=1e-6)
    truth = target_arrays(s, t0, HOR, THR)
    choice, table = sp.choose_variants(est, truth)
    assert len(choice) == HOR and set(choice) <= set(sp.VARIANTS)
    point = sp.point_forecast(est, choice)
    eq = sp.error_quantiles(point, truth)
    assert (eq[0] <= eq[1]).all()
    q = sp.quantile_forecast(point, eq)
    assert q.shape == (len(t0), HOR, 3) and (np.diff(q, axis=-1) >= 0).all()


def test_scores_of_a_perfect_forecast(synthetic):
    s, idx = synthetic["store"], synthetic["index"]
    t0 = idx.loc[idx.block == "val", "t0"].to_numpy()[:500]
    truth = target_arrays(s, t0, HOR, THR)
    k = truth["power"] / truth["p_clear"]          # exact k* (unclipped)
    q = np.stack([k - 0.01, k, k + 0.01], -1)
    sc = score(q, truth, PROJECT["capacity_mw"], PROJECT["focus_horizons_min"])
    assert np.allclose(sc.rmse_mw, 0, atol=1e-3) and np.allclose(sc.coverage_pct, 100)
    assert np.allclose(sc.r2, 1, atol=1e-6) and np.allclose(sc.wmape_pct, 0, atol=1e-4)
    assert (sc.drop("all").n <= len(t0)).all() and sc.loc["all", "n"] == truth["mask"].sum()


def test_point_metrics_known_values():
    """MAE, RMSE, bias, nRMSE, wMAPE, MARRE and R2 on a hand-computed case."""
    p = np.array([[100.0, 300.0], [500.0, 900.0]])          # measured MW, 2 samples x 2 horizons
    f = p + np.array([[10.0, -30.0], [20.0, 0.0]])          # median forecast MW
    truth = {"power": p, "p_clear": np.full_like(p, 1000.0), "y": p / 1000, "mask": np.ones_like(p, bool)}
    q = np.stack([f / 1000 - 0.1, f / 1000, f / 1000 + 0.1], -1)
    row = score(q, truth, capacity_mw=1000.0, horizons=[1, 2]).loc["all"]
    e = np.array([10.0, -30.0, 20.0, 0.0])
    y = p.reshape(-1)
    assert np.isclose(row.mae_mw, 15.0) and np.isclose(row.bias_mw, 0.0)
    assert np.isclose(row.rmse_mw, np.sqrt(np.mean(e ** 2)))
    assert np.isclose(row.nrmse_pct, 100 * np.sqrt(np.mean(e ** 2)) / 1000)
    assert np.isclose(row.wmape_pct, 100 * 60 / 1800)
    assert np.isclose(row.marre_pct, 100 * 15 / 800)
    assert np.isclose(row.r2, 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
