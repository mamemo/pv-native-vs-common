"""Training loop: autocast dtype and stop reason (src/training.py)."""

import copy

import pytest
import torch
import yaml

from src.training import amp_dtype, run
from src.utils.repro import REPO_ROOT

CFG = yaml.safe_load((REPO_ROOT / "tests" / "dummy.yaml").read_text())


def test_amp_dtype_defaults_to_bfloat16_on_cuda():
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    cfg = copy.deepcopy(CFG)
    assert amp_dtype(cfg, cuda) is torch.bfloat16
    assert amp_dtype(cfg, cpu) is None
    cfg["train"]["amp_dtype"] = "float16"
    assert amp_dtype(cfg, cuda) is torch.float16
    cfg["train"]["mixed_precision"] = False
    assert amp_dtype(cfg, cuda) is None


def test_fp16_attention_overflow_is_why_bf16_is_used():
    """The raw q.k product of PyOmniTS attention can exceed float16's range; bfloat16 holds it."""
    q = torch.full((1, 1, 1, 64), 64.0)
    k = torch.full((1, 1, 1, 64), 44.0)
    raw = torch.einsum("blhe,bshe->bhls", q, k)          # 64 * 44 * 64 = 180224 > 65504
    assert torch.isinf(raw.half()).all()
    assert torch.isfinite(raw.bfloat16()).all()


@pytest.mark.parametrize("max_epochs,patience,lr,expected", [(2, 10, 1e-3, "max_epochs"), (30, 1, 0.0, "early_stop")])
def test_stop_reason_is_recorded(tmp_path, max_epochs, patience, lr, expected):
    cfg = copy.deepcopy(CFG)
    cfg["device"] = "cpu"
    cfg["data"].update(n_train=256, n_val=64)
    cfg["train"].update(max_epochs=max_epochs, patience=patience, lr=lr)   # lr 0: no improvement after epoch 0
    s = run(cfg, results_root=tmp_path, quiet=True)
    assert s["stop_reason"] == expected
