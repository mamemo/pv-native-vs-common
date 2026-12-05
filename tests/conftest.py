"""Builds the synthetic sample (data/sample/, no plant data) before the tests that need it."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pytest_sessionstart(session):
    if not (ROOT / "data" / "sample" / "target.parquet").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "data" / "make_synthetic.py")], check=True)
