"""Observation store for one fold: every input series transformed, standardised
with the fold's training statistics, and tagged with the time each value becomes available.

Times are integer minutes since the Unix epoch. For every series, `t` (the value's timestamp)
and `avail` (when a forecaster could first use it) are sorted and non-decreasing, so window
lookups are binary searches.

Availability (configs/project.yaml):
    sensor          avail = t                        (real time)
    MERRA-2         avail = t + 30 + extra latency   (hourly average stamped at the midpoint)
    IRBT            avail = t + irbt_latency_min     (assumed operational latency)
    coarsened value avail = max(bin end, latest member's avail)

Temporal support: every series also carries (sampling interval, averaging window) in
minutes, as the regime presents it. Native: interval = the source rate; window = the rate for an
average (MERRA-2 hourly means), 0 for an instantaneous reading (sensors, IRBT). Coarsened to m min:
(m, max(m, native window)). Forward-filled onto the 1-min grid (regime ii): (1, native window).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"


@dataclass
class Obs:
    t: np.ndarray       # int64 minutes, timestamp of the value (bin centre for coarsened values)
    avail: np.ndarray   # int64 minutes, first time the value may be used
    v: np.ndarray       # float32, transformed and standardised value


def to_minutes(ts) -> np.ndarray:
    """tz-aware timestamps -> int64 minutes since the epoch."""
    return (pd.DatetimeIndex(ts).asi8 // 60_000_000_000).astype(np.int64)


def regime_configs() -> dict:
    return yaml.safe_load((CONFIGS / "regimes.yaml").read_text())


class Store:
    """All model-input series of one fold.

    `series_dir` holds <series_id>.parquet (timestamp_gst, value); `target` is the fold's
    target table (target construction); `norm` the fold's normalisation dict; `catalogue` the series
    catalogue (series.csv). Defaults point at the real data of `fold`.
    """

    def __init__(self, fold: str | None = None, series_dir: Path | None = None, target: pd.DataFrame | None = None,
                 norm: dict | None = None, catalogue: pd.DataFrame | None = None, project: dict | None = None):
        project = project or yaml.safe_load((CONFIGS / "project.yaml").read_text())
        series_dir = series_dir or REPO_ROOT / "data" / "interim"
        if target is None:
            target = pd.read_parquet(REPO_ROOT / "data" / "processed" / fold / "target.parquet")
        if norm is None:
            norm = yaml.safe_load((CONFIGS / "folds" / fold / "normalization.yaml").read_text())
        catalogue = catalogue if catalogue is not None else pd.read_csv(series_dir / "series.csv")
        av = project["availability"]

        tgt = target.set_index("timestamp_gst")
        self.target_t = to_minutes(tgt.index)
        self.kstar = tgt.kstar.to_numpy(np.float32)
        self.elevation = tgt.elevation.to_numpy(np.float32)
        self.p_clear = tgt.p_clear_mw.to_numpy(np.float32)
        self.power = tgt.power_mw.to_numpy(np.float32)    # measured MW: the truth for every MW metric
        self.excluded = tgt.excluded.to_numpy(bool)

        self.series: dict[str, Obs] = {}
        self.support: dict[str, tuple[int, int]] = {}
        for r in catalogue.itertuples():
            df = pd.read_parquet(series_dir / f"{r.series_id}.parquet").set_index("timestamp_gst")
            t = to_minutes(df.index)
            if r.source == "sensor":
                lag = av["sensor_latency_min"]
            elif r.source == "irbt":
                lag = av["irbt_latency_min"]
            else:  # MERRA-2 hourly averages stamped at the interval midpoint
                lag = r.rate_min // 2 + av["merra2_extra_latency_min"]
            raw = df.value.to_numpy(np.float64)

            if r.series_id == "active_power":   # power history enters as the fold's k*
                pos = np.searchsorted(self.target_t, t)
                assert np.array_equal(self.target_t[pos], t), "power and target timestamps differ"
                vals = {"active_power": self.kstar[pos].astype(np.float64)}
            elif r.series_id in ("poa_irrad", "ghi"):
                ref = tgt.poa_clear if r.series_id == "poa_irrad" else tgt.ghi_clear
                ref = ref.reindex(df.index).to_numpy(np.float64)
                vals = {r.series_id: np.clip(raw / np.maximum(ref, 50.0), 0.0, 1.5)}
            elif r.series_id == "wind_direction":
                rad = np.deg2rad(raw)
                vals = {"wind_dir_sin": np.sin(rad), "wind_dir_cos": np.cos(rad)}
            else:
                vals = {r.series_id: raw}

            for name, x in vals.items():
                n = norm[name]
                z = ((x - n["mean"]) / (n["std"] if n["std"] > 0 else 1.0)).astype(np.float32)
                self.series[name] = Obs(t=t, avail=t + lag, v=z)
                window = int(r.rate_min) if "average" in str(r.value_type) else 0
                self.support[name] = (int(r.rate_min), window)
        self.names = list(self.series)

    # ----------------------------------------------------------------------------------
    def view(self, regime: str) -> "View":
        """The series as a regime presents them (coarsened, dropped, forward-filled)."""
        cfg = regime_configs()
        spec = cfg["regimes"][regime]
        groups = cfg["groups"]
        drop = {s for g in spec.get("drop", []) for s in groups[g]}
        coarsen = {s: m for g, m in spec.get("coarsen", {}).items() for s in groups[g]}
        assert "active_power" not in drop and "active_power" not in coarsen, "power history stays at 1 min"
        ffill = bool(spec.get("ffill_1min", False))
        out, support = {}, {}
        for name in self.names:
            if name in drop:
                continue
            interval, window = self.support[name]
            if name in coarsen:
                out[name] = coarsen_obs(self.series[name], coarsen[name])
                interval, window = coarsen[name], max(coarsen[name], window)
            else:
                out[name] = self.series[name]
            support[name] = (1 if ffill else interval, window)
        return View(regime=regime, series=out, ffill_1min=ffill, support=support)


@dataclass
class View:
    regime: str
    series: dict[str, Obs]
    ffill_1min: bool
    support: dict[str, tuple[int, int]]   # (sampling interval, averaging window), minutes

    @property
    def names(self) -> list[str]:
        return list(self.series)


def coarsen_obs(o: Obs, minutes: int) -> Obs:
    """Average into clock-aligned bins of `minutes`; value at the bin centre, available at the bin end
    (or later, if a member becomes available later)."""
    b = (o.t // minutes) * minutes
    starts, first = np.unique(b, return_index=True)
    sums = np.add.reduceat(o.v.astype(np.float64), first)
    counts = np.diff(np.append(first, len(b)))
    last_avail = np.maximum.reduceat(o.avail, first)
    avail = np.maximum(starts + minutes, last_avail)
    return Obs(t=starts + minutes // 2, avail=avail, v=(sums / counts).astype(np.float32))
