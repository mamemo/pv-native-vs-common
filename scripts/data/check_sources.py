"""Check the frozen raw sources before running the pipeline: rows, period (Gulf time), time step, variables
and missing values of every source in configs/sources.yaml, as the pipeline reads them.

    uv run python scripts/data/check_sources.py

Compare the output with the expected values in data/README.md (section 0, step 4).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.sources import load_source, source_configs  # noqa: E402


def main() -> None:
    for name in source_configs():
        df = load_source(name)
        step = df.index.to_series().diff().median()
        print(f"{name:13s} {len(df):>9,d} rows  {df.index.min():%Y-%m-%d %H:%M} .. {df.index.max():%Y-%m-%d %H:%M}"
              f" (Gulf time)  step {int(step.total_seconds() // 60)} min  {df.shape[1]:2d} variables"
              f"  {int(df.isna().sum().sum())} missing values")


if __name__ == "__main__":
    main()
