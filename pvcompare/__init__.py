"""Study code: runners, extra models, sky classes, run selection. Importing the package puts the repository
root on sys.path, so the shared library (`src/`: data store, batches, training loop, metrics, HyperIMTS /
ReIMTS / iTransformer wrappers) and the vendored PyOmniTS models can be imported."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]       # repository root (src/, data/, configs/, results/, ...)
STUDY_ROOT = REPO_ROOT                                 # kept as a separate name: configs/, results/, reports/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def results_root(smoke: bool = False) -> Path:
    """results/, or for smoke tests $PVC_SMOKE_ROOT (set by 00_smoke_test.sh, shared by all its steps) or a
    new results/_smoke/<date-time>/."""
    import datetime as dt
    import os

    if not smoke:
        return STUDY_ROOT / "results"
    env = os.environ.get("PVC_SMOKE_ROOT")
    if env:
        return Path(env).resolve()
    return STUDY_ROOT / "results" / "_smoke" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
