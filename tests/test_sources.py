import pytest

from src.data.sources import PROJECT_TZ, load_source, raw_path, source_configs

pytestmark = pytest.mark.skipif(not raw_path("sensor").exists(), reason="raw data not present")


@pytest.mark.parametrize("name", list(source_configs()))
def test_sources_load_in_gulf_time(name):
    df = load_source(name)
    assert str(df.index.tz) == PROJECT_TZ
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates


def test_sensor_kept_local_clock():
    # File is already Gulf time: its first row must stay at 00:00, not shift by 4 h.
    assert load_source("sensor").index[0].isoformat() == "2023-05-18T00:00:00+04:00"


def test_utc_sources_shift_by_four_hours():
    assert load_source("merra2_dust").index[0].isoformat() == "2023-01-01T04:30:00+04:00"


def test_irbt_parts_join_without_gap():
    s = load_source("irbt")["IRBT_K"]
    assert s.index[0].isoformat() == "2023-01-01T04:00:00+04:00"
    assert s.index[-1].isoformat() == "2026-01-01T03:30:00+04:00"
    assert (s.index.to_series().diff().dropna() == "30min").all()
    # 2025 uses the user-filled CSV; only 2023-2024 gaps remain (filled in cleaning).
    assert s["2025"].notna().all()
