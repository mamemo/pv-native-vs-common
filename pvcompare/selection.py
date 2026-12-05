"""Which runs stand for each model x regime in the report, the test evaluation and the efficiency profile:
the latest finished run of each fold in results/runs/<model>/<regime>/."""

from __future__ import annotations

from pathlib import Path


def run_dir(root: Path, model: str, regime: str, smoke: bool = False) -> Path:
    """Folder holding the runs (one per fold) of model x regime."""
    return root / "runs" / model / regime


def latest_finished(rdir: Path, fold: str, seed: int = 0) -> Path | None:
    """Latest run of `fold` in rdir with scores and a summary."""
    c = [d for d in sorted(rdir.glob(f"*_{fold}_s{seed}")) if (d / "scores_val.csv").exists()
         and (d / "summary.json").exists()]
    return c[-1] if c else None


def selected_runs(root: Path, models: list[str], folds: list[str], smoke: bool = False) -> dict:
    """(model, regime, fold) -> the latest finished run of that fold."""
    runs = {}
    for m in models:
        for r in [d.name for d in sorted((root / "runs" / m).glob("*")) if d.is_dir() and not d.name.startswith("_")]:
            for f in folds:
                d = latest_finished(run_dir(root, m, r, smoke), f)
                if d is not None:
                    runs[(m, r, f)] = d
    return runs
