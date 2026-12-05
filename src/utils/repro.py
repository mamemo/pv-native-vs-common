"""Reproducibility helpers: seeding, git provenance, run directories, split guard."""

from __future__ import annotations

import datetime as dt
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SPLITS = ("train", "val")
TEST_SPLIT = "test"


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch, and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Required by cuBLAS for deterministic matmuls on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_info() -> dict:
    """Commit hash of this repo and the pinned PyOmniTS submodule, plus a dirty flag (changes to tracked files)."""
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": _git("status", "--porcelain", "--untracked-files=no") != "",   # tracked files only (outputs are untracked)
        "pyomnits_commit": _git("rev-parse", "HEAD", cwd=REPO_ROOT / "external" / "PyOmniTS"),
    }


def make_run_dir(run_name: str, seed: int, root: Path | None = None) -> Path:
    """Create results/<timestamp>_<run_name>_s<seed>/ and return it."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = (root or REPO_ROOT / "results") / f"{stamp}_{run_name}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def allowed_splits(final_test: bool) -> tuple[str, ...]:
    """Splits a run may read. The test split is only reachable with --final-test."""
    return EVAL_SPLITS + ((TEST_SPLIT,) if final_test else ())


def check_split_access(split: str, final_test: bool) -> None:
    """Raise if code tries to read a split it is not allowed to; call in every loader."""
    if split not in allowed_splits(final_test):
        raise PermissionError(
            f"Split '{split}' is locked. The test split is read only by scripts run with --final-test."
        )


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
