"""Checks on target construction outputs (skipped until scripts/data/targets.py has run) and ramp unit tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.ramps import events, label

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
built = pytest.mark.skipif(not (P / "fold1" / "target.parquet").exists(), reason="run scripts/data/targets.py first")


def test_rate_rule_and_events():
    idx = pd.date_range("2024-01-01 10:00", periods=10, freq="1min", tz="Asia/Dubai")
    p = pd.Series([0.5, 0.5, 0.5, 0.3, 0.3, 0.3, 0.3, 0.3, 0.45, 0.45], index=idx)  # -0.2 drop, +0.15 rise
    theta = {w: {"P99": 1.0, "P99.9": 1.0} for w in (1, 5, 15, 30, 60)}
    lab = label(p, theta, 0.10, pd.Series(True, index=idx))
    assert lab["rate10_w1_down"].sum() == 1 and lab["rate10_w1_up"].sum() == 1
    assert lab["rate10_w5_down"].sum() == 5  # the drop stays inside a 5-min window for 5 minutes
    ev = events(lab["rate10_w1_down"], p * 1640, 1)
    assert len(ev) == 1 and ev.change_mw.iloc[0] == pytest.approx(-0.2 * 1640)


def test_folds_disjoint_ordered_and_expanding():
    from src.data import splits
    prev_train = 0
    for f in splits.fold_names():
        d = splits.fold_days(f)
        assert not (d["train"] & d["val"] or d["train"] & d["test"] or d["val"] & d["test"])
        assert max(d["train"]) < min(d["val"]) and max(d["val"]) < min(d["test"])
        assert len(d["train"]) > prev_train  # expanding window
        prev_train = len(d["train"])
    # evaluation definitions are fitted on data before every validation and test day
    first = min(min(splits.fold_days(f)["val"]) for f in splits.fold_names())
    assert max(splits.fold_days(splits.definitions_fold())["train"]) < first


@built
@pytest.mark.parametrize("fold", ["fold1", "fold2", "fold3"])
def test_target_complete_and_bounded(fold):
    t = pd.read_parquet(P / fold / "target.parquet")
    assert t.kstar.notna().all() and t.kstar.between(0, 1.5).all()
    assert (t.p_clear_mw <= 1640 + 1e-6).all() and (t.p_clear_mw >= 0).all()
    assert set(t.split) <= {"train", "val", "test", "none"}


@built
@pytest.mark.parametrize("fold", ["fold1", "fold2", "fold3"])
def test_clear_sky_unbiased_on_clear_training_minutes(fold):
    cfg = yaml.safe_load((ROOT / "configs" / "folds" / fold / "clearsky_model.yaml").read_text())
    assert abs(cfg["bias_check_clear_minutes_below_cap"]["train"]["median"] - 1) < 0.05


@built
def test_ramp_labels_only_in_daylight():
    t = pd.read_parquet(P / "fold1" / "target.parquet")
    lab = pd.read_parquet(P / "ramp_labels.parquet")
    night = (t.elevation <= 10).to_numpy()
    assert not lab.drop(columns="timestamp_gst").to_numpy()[night].any()
