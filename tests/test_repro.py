import pytest
import torch

from src.utils.repro import allowed_splits, check_split_access, set_seed


def test_seed_makes_runs_identical():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    assert torch.equal(a, torch.randn(5))


def test_test_split_locked_without_flag():
    assert "test" not in allowed_splits(final_test=False)
    with pytest.raises(PermissionError):
        check_split_access("test", final_test=False)


def test_test_split_open_with_flag():
    check_split_access("test", final_test=True)
