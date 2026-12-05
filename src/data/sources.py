"""Read the active frozen version of each raw source, with timestamps in Gulf time.

No cleaning or resampling happens here; that is scripts/data/clean.py. Conventions per source live in
configs/sources.yaml and the active raw version in configs/raw_manifest.yaml.
"""

from __future__ import annotations

import zipfile
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES_CFG = REPO_ROOT / "configs" / "sources.yaml"
MANIFEST = REPO_ROOT / "configs" / "raw_manifest.yaml"

# Project clock: Gulf Standard Time, fixed UTC+4 (no daylight saving). Every timestamp the
# pipeline produces is tz-aware in this zone, so pvlib and comparisons stay unambiguous.
PROJECT_TZ = "Asia/Dubai"
TIME_INDEX = "timestamp_gst"


@lru_cache
def source_configs() -> dict:
    return yaml.safe_load(SOURCES_CFG.read_text())


def raw_dir(name: str) -> Path:
    """Folder of the active frozen version of a source."""
    cfg = source_configs()[name]
    manifest = yaml.safe_load(MANIFEST.read_text())["sources"][cfg["raw_source"]]
    return REPO_ROOT / "data" / "raw" / cfg["raw_source"] / manifest["active"]


def raw_path(name: str, file: str | None = None) -> Path:
    """Path of a file in the active frozen version of a source."""
    return raw_dir(name) / (file or source_configs()[name]["file"])


def variable_meta(name: str) -> dict[str, dict]:
    """{variable: {unit, group, ...}} for one source."""
    cfg = source_configs()[name]
    if "variables" in cfg:
        return cfg["variables"]
    meta = pd.read_csv(raw_path(name, cfg["variables_from"]))
    meta = meta[meta["output_file"] == cfg["file"]]
    return {
        row.variable: {"unit": row.units, "group": cfg["group"], "description": row.description}
        for row in meta.itertuples()
    }


def _read_part(part: dict, base: dict, raw_source_dir: Path) -> pd.DataFrame:
    path = raw_source_dir / part["file"]
    if "member" in part:
        with zipfile.ZipFile(path) as z, z.open(part["member"]) as f:
            df = pd.read_csv(f, encoding="utf-8-sig")
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")  # utf-8-sig drops a BOM if present
    fmt = part["time_format"]
    ts = pd.to_datetime(df.pop(part["time_column"]), format="ISO8601" if fmt == "ISO8601" else fmt)
    ts = ts.dt.tz_localize(base["timezone"]) if ts.dt.tz is None else ts
    df.index = pd.DatetimeIndex(ts.dt.tz_convert(PROJECT_TZ), name=TIME_INDEX)
    return df.rename(columns=part.get("rename", {}))


def load_source(name: str) -> pd.DataFrame:
    """Wide table indexed by `timestamp_gst` (tz-aware, Gulf time), one column per variable.

    A source is one file, or several `parts` (e.g. extractions for different years) that
    are concatenated in time order.
    """
    cfg = source_configs()[name]
    parts = cfg.get("parts", [cfg])
    df = pd.concat([_read_part(p, cfg, raw_dir(name)) for p in parts]).sort_index()
    if df.index.has_duplicates:
        raise ValueError(f"{name}: overlapping timestamps between parts")
    return df[list(variable_meta(name))]
