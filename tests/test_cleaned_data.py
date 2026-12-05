"""Checks on the cleaning output in data/interim/ (skipped until scripts/data/clean.py has run)."""

from pathlib import Path

import pandas as pd
import pytest

INTERIM = Path(__file__).resolve().parents[1] / "data" / "interim"
pytestmark = pytest.mark.skipif(not (INTERIM / "series.csv").exists(), reason="run scripts/data/clean.py first")


def catalogue():
    return pd.read_csv(INTERIM / "series.csv") if (INTERIM / "series.csv").exists() else pd.DataFrame(columns=["series_id"])


@pytest.mark.parametrize("series_id", catalogue().series_id.tolist())
def test_series_complete_and_ordered(series_id):
    df = pd.read_parquet(INTERIM / f"{series_id}.parquet")
    assert df.value.notna().all(), "the final dataset must have no missing values"
    t = df.timestamp_gst
    assert str(t.dt.tz) == "Asia/Dubai"
    assert t.is_monotonic_increasing and not t.duplicated().any()


@pytest.mark.parametrize("series_id", catalogue().series_id.tolist())
def test_only_missing_timestamps_were_removed(series_id):
    """Every timestamp on the native grid is present except those inside recorded data gaps."""
    cat = catalogue().set_index("series_id")
    df = pd.read_parquet(INTERIM / f"{series_id}.parquet")
    grid = pd.date_range(df.timestamp_gst.iloc[0], df.timestamp_gst.iloc[-1], freq=f"{cat.rate_min[series_id]}min")
    absent = grid.difference(pd.DatetimeIndex(df.timestamp_gst))
    ex = pd.read_parquet(INTERIM / "exclusions.parquet")
    gaps = ex[(ex.reason == "data_gap") & (ex.series_id == series_id)]
    inside = pd.Series(False, index=absent)
    for g in gaps.itertuples():
        inside |= (absent >= g.start) & (absent <= g.end)
    assert inside.all(), f"{(~inside).sum()} timestamps missing outside recorded gaps"


def test_exclusions_schema():
    ex = pd.read_parquet(INTERIM / "exclusions.parquet")
    assert set(ex.reason) <= {"curtailment", "outage", "data_gap", "data_artifact"}
    assert (ex.end >= ex.start).all()
