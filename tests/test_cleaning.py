"""Unit tests for src/data/cleaning.py on small made-up series (no plant data needed)."""

import numpy as np
import pandas as pd

from src.data.cleaning import bool_runs, complete_series, detect_curtailment

TZ = "Asia/Dubai"


def series(values, freq="30min"):
    idx = pd.date_range("2024-01-01", periods=len(values), freq=freq, tz=TZ)
    return pd.Series(values, index=idx, dtype=float, name="x")


def test_short_gap_is_interpolated():
    out, removed = complete_series(series([1, np.nan, 3, 4]), rate_min=30, max_fill_min=60)
    assert out.value.tolist() == [1, 2, 3, 4]
    assert out.filled.tolist() == [False, True, False, False]
    assert removed.empty


def test_long_gap_removes_only_missing_timestamps():
    vals = [1] + [np.nan] * 5 + [7, 8]
    out, removed = complete_series(series(vals), rate_min=30, max_fill_min=60)
    assert len(out) == 3 and out.value.notna().all()  # only the 5 missing timestamps are gone
    assert removed.missing_timestamps.tolist() == [5]
    assert removed.start[0] == series(vals).index[1] and removed.end[0] == series(vals).index[5]


def test_absent_timestamps_count_as_missing():
    s = series([1, 2, 3, 4]).drop(series([1, 2, 3, 4]).index[1])
    out, _ = complete_series(s, rate_min=30, max_fill_min=60)
    assert len(out) == 4 and out.filled.sum() == 1


def test_bool_runs():
    r = bool_runs(series([0, 1, 1, 0, 1]).astype(bool))
    assert r.n.tolist() == [2, 1]


def _clear_day(power_scale):
    idx = pd.date_range("2024-03-01 06:00", "2024-03-01 18:00", freq="1min", tz=TZ)
    shape = np.clip(np.sin(np.pi * (np.arange(len(idx)) / (len(idx) - 1))), 0, None)
    ghi_cs = pd.Series(900 * shape, index=idx)
    poa = pd.Series(1000 * shape, index=idx)
    p = 1.6 * poa * power_scale
    return pd.DataFrame({"active_power": p, "poa_irrad": poa, "ghi": ghi_cs}), ghi_cs


def test_flat_setpoint_under_clear_sky_is_curtailment():
    sensor, ghi_cs = _clear_day(np.ones(721))
    reference, _ = _clear_day(np.ones(721))
    sensor.loc["2024-03-01 11:00":"2024-03-01 13:00", "active_power"] = 600.0  # setpoint
    # a normal month is needed for the reference ratio: append the same clear day, uncurtailed
    sensor = pd.concat([sensor, reference.set_axis(reference.index + pd.Timedelta(days=1))])
    ghi_cs = pd.concat([ghi_cs, ghi_cs.set_axis(ghi_cs.index + pd.Timedelta(days=1))])
    periods, _ = detect_curtailment(sensor, ghi_cs)
    c = periods[periods.reason == "curtailment"]
    assert len(c) == 1
    assert c.start.iloc[0] <= pd.Timestamp("2024-03-01 11:00", tz=TZ) + pd.Timedelta(minutes=5)
    assert c.end.iloc[0] >= pd.Timestamp("2024-03-01 13:00", tz=TZ) - pd.Timedelta(minutes=5)


def test_normal_clear_day_has_no_curtailment():
    sensor, ghi_cs = _clear_day(np.ones(721))
    periods, _ = detect_curtailment(sensor, ghi_cs)
    assert (periods.reason == "curtailment").sum() == 0
