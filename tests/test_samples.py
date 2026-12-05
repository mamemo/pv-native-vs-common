"""Sample construction checks. Synthetic-sample tests always run (tests/conftest.py builds data/sample/ when missing);
real-data tests are skipped until scripts/data/samples.py has run."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.datasets import GridDataset, NativeDataset, lag_features, window
from src.data.samples import build_index
from src.data.store import Store, regime_configs, to_minutes

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
PROJECT = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text())
CTX, HOR, THR = PROJECT["context_min"], PROJECT["horizon_min"], PROJECT["solar_elevation_threshold_deg"]
REGIMES = ["native", "ffill_1min", "coarse60", "power_only", "e4b_irbt_to_60", "e10_1min_to_15",
           "e10_matched_drop_merra"]


# --------------------------------------------------------------------------------------
# Synthetic sample
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic():
    target = pd.read_parquet(SAMPLE / "target.parquet")
    fold_days = {b: set(pd.to_datetime(v).date) for b, v in yaml.safe_load((SAMPLE / "folds.yaml").read_text())["fold1"].items()}
    cat = pd.read_csv(SAMPLE / "series.csv")
    # normalisation from training days, computed from the same transforms the store applies
    names = ["active_power", "poa_irrad", "ghi", "temperature", "humidity", "wind_speed", "wind_dir_sin",
             "wind_dir_cos"] + [s for s in cat.series_id if s not in ("active_power", "poa_irrad", "ghi", "temperature",
                                                                    "humidity", "wind_speed", "wind_direction")]
    raw = Store(series_dir=SAMPLE, target=target, catalogue=cat, project=PROJECT,
                norm={n: {"mean": 0.0, "std": 1.0} for n in names})
    train_t = to_minutes(pd.DatetimeIndex([pd.Timestamp(d, tz="Asia/Dubai") for d in sorted(fold_days["train"])]))
    lo, hi = train_t.min(), train_t.max() + 1440
    norm = {}
    for n, o in raw.series.items():
        v = o.v[(o.t >= lo) & (o.t < hi)]
        norm[n] = {"mean": float(v.mean()), "std": float(v.std()) or 1.0}
    store = Store(series_dir=SAMPLE, target=target, catalogue=cat, project=PROJECT, norm=norm)
    sky = None
    index, counts = build_index(store, fold_days, PROJECT, sky)
    ex = pd.read_parquet(SAMPLE / "exclusions.parquet")
    return {"store": store, "index": index, "counts": counts, "target": target, "ex": ex, "fold_days": fold_days}


def test_issue_times_daylight_and_outside_exclusions(synthetic):
    s, idx = synthetic["store"], synthetic["index"]
    assert len(idx) > 1000
    pos = np.searchsorted(s.target_t, idx.t0.to_numpy())
    assert (s.elevation[pos] > THR).all()
    for e in synthetic["ex"].itertuples():
        a, b = to_minutes([e.start])[0], to_minutes([e.end])[0]
        # no sample window [t0 - CTX, t0 + HOR] may touch the excluded period
        assert not ((idx.t0 + HOR >= a) & (idx.t0 - CTX <= b)).any()


def test_blocks_follow_fold_days(synthetic):
    idx = synthetic["index"]
    for b, days in synthetic["fold_days"].items():
        assert set(idx[idx.block == b].date) <= days


@pytest.mark.parametrize("regime", REGIMES)
def test_inputs_respect_time_and_availability(synthetic, regime):
    s, idx = synthetic["store"], synthetic["index"]
    view = s.view(regime)
    rng = np.random.default_rng(0)
    for t0 in rng.choice(idx.t0.to_numpy(), 25, replace=False):
        for name, o in view.series.items():
            w = window(o, int(t0), CTX)
            assert (o.t[w] <= t0).all() and (o.t[w] > t0 - CTX).all(), f"{name}: outside (t0 - ctx, t0]"
            assert (o.avail[w] <= t0).all(), f"{name}: used before it is available"


@pytest.mark.parametrize("regime", REGIMES)
def test_native_and_grid_loaders(synthetic, regime):
    s, idx = synthetic["store"], synthetic["index"]
    view = s.view(regime)
    nat = NativeDataset(s, view, idx, PROJECT, "test")
    grid = GridDataset(s, view, idx, PROJECT, "test")
    for i in np.random.default_rng(1).choice(len(nat), 20, replace=False):
        a, g = nat[int(i)], grid[int(i)]
        assert torch_all_finite(a["obs_v"]) and torch_all_finite(g["x"]), "missing input values"
        assert (a["obs_t"] <= 0).all() and (a["obs_t"] > -CTX).all(), "same window for every representation"
        assert g["x"].shape == (CTX, len(view.names))
        p = view.names.index("active_power")
        assert int((a["obs_s"] == p).sum()) == CTX, "power history stays at 1 min in every regime"
        assert np.array_equal(a["y"].numpy(), g["y"].numpy())


def torch_all_finite(t) -> bool:
    return bool(np.isfinite(t.numpy()).all())


def test_training_rotates_through_all_issue_times(synthetic):
    s, idx = synthetic["store"], synthetic["index"]
    ds = NativeDataset(s, s.view("native"), idx, PROJECT, "train")
    stride = PROJECT["train_issue_stride_min"]
    seen = []
    for e in range(stride):
        ds.set_epoch(e)
        seen.append(set(ds.t0.tolist()))
    assert set().union(*seen) == set(ds.t0_all.tolist()), "every issue time used over `stride` epochs"
    assert all(not (a & b) for i, a in enumerate(seen) for b in seen[i + 1:]), "epochs use disjoint subsets"
    assert max(map(len, seen)) - min(map(len, seen)) <= 0.05 * len(ds.t0_all) / stride + 2, "balanced epochs"
    val = NativeDataset(s, s.view("native"), idx, PROJECT, "val")
    val.set_epoch(3)
    assert len(val) == len(val.t0_all), "validation uses every minute"


def test_targets_and_mask_match_target_file(synthetic):
    s, idx, tgt = synthetic["store"], synthetic["index"], synthetic["target"].set_index("timestamp_gst")
    ds = NativeDataset(s, s.view("native"), idx, PROJECT, "val")
    i = len(ds) // 2
    item = ds[i]
    t0 = pd.Timestamp(int(item["t0"]) * 60_000_000_000, tz="UTC").tz_convert("Asia/Dubai")
    future = tgt.loc[t0 + pd.Timedelta(minutes=1): t0 + pd.Timedelta(minutes=HOR)]
    assert np.allclose(item["y"].numpy(), future.kstar.to_numpy(np.float32))
    assert np.array_equal(item["y_mask"].numpy(), (future.elevation > THR).to_numpy())


def test_coarsened_values_available_after_their_bin(synthetic):
    view = synthetic["store"].view("coarse60")
    o = view.series["poa_irrad"]
    assert (o.avail >= o.t + 30).all()   # centre + half bin = bin end
    assert np.all(np.diff(o.avail) >= 0) and np.all(np.diff(o.t) > 0)


def test_regimes_keep_power_and_cover_all_groups():
    cfg = regime_configs()
    for name, spec in cfg["regimes"].items():
        assert "power" not in spec.get("drop", []) and "power" not in spec.get("coarsen", {}), name


def test_lag_features_complete(synthetic):
    s, idx = synthetic["store"], synthetic["index"]
    view = s.view("native")
    rates = {n: 1 for n in view.names}
    rates.update({n: 30 for n in regime_configs()["groups"]["irbt"]})
    rates.update({n: 60 for n in regime_configs()["groups"]["merra"]})
    lf = lag_features(view, idx.t0.to_numpy(), rates, CTX)
    assert len(lf) == len(idx) and not lf.isna().any().any()
    assert (lf["IRBT_K_age_min"] >= PROJECT["availability"]["irbt_latency_min"]).all()


# --------------------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------------------

P = ROOT / "data" / "processed"
built = pytest.mark.skipif(not (P / "fold1" / "samples.parquet").exists(), reason="run scripts/data/samples.py first")


@built
@pytest.mark.parametrize("fold", ["fold1", "fold2", "fold3"])
def test_real_samples_avoid_exclusions(fold):
    idx = pd.read_parquet(P / fold / "samples.parquet")
    ex = pd.read_parquet(ROOT / "data" / "interim" / "exclusions.parquet")
    t0 = idx.t0.to_numpy()
    for e in ex.itertuples():
        a, b = to_minutes([e.start])[0], to_minutes([e.end])[0]
        lo, hi = np.searchsorted(t0, a - HOR), np.searchsorted(t0, b + CTX, side="right")
        assert lo == hi, f"{fold}: sample window overlaps exclusion at {e.start}"


@built
def test_real_standardisation_matches_phase3():
    """Store values on fold1 training daylight have mean ~0 and std ~1 (target construction statistics)."""
    from src.data import splits
    store = Store("fold1")
    days = sorted(splits.fold_days("fold1")["train"])
    lo = to_minutes([pd.Timestamp(days[0], tz="Asia/Dubai")])[0]
    hi = to_minutes([pd.Timestamp(days[-1], tz="Asia/Dubai")])[0] + 1440
    el = pd.Series(store.elevation, index=store.target_t)
    for name in ["poa_irrad", "ghi", "temperature", "active_power"]:
        o = store.series[name]
        m = (o.t >= lo) & (o.t < hi) & (el.reindex(o.t).to_numpy() > 0)
        assert abs(o.v[m].mean()) < 0.02 and abs(o.v[m].std() - 1) < 0.02, name
