"""Sun position and clear-sky irradiance for the plant (pvlib).

Cleaning uses these for plausibility and clock checks; target construction builds clear-sky power on top.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import pvlib
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def plant() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "plant.yaml").read_text())


def location() -> pvlib.location.Location:
    p = plant()
    return pvlib.location.Location(p["latitude"], p["longitude"], tz=p["timezone_local"], altitude=p["altitude_m"])


def solar_position(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Columns include `elevation` and `azimuth` (degrees)."""
    return location().get_solarposition(index)


def clearsky_ghi(index: pd.DatetimeIndex) -> pd.Series:
    """Ineichen clear-sky GHI (W/m2) with pvlib's Linke turbidity climatology."""
    return location().get_clearsky(index, model="ineichen")["ghi"]
