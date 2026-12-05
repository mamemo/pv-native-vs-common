"""Training loop shared by pvcompare/runner.py (tuning trials and final runs).

Shared protocol: AdamW (lr 1e-3, weight decay 0.01), linear warm-up then cosine
decay, mixed precision on CUDA (bfloat16 autocast by default, see `amp_dtype`), batch size 32 (optionally as
`grad_accum_steps` smaller batches), validation pinball loss after every epoch, stop
after `patience` epochs without improvement (max `max_epochs`), keep the best checkpoint.

Each run writes to <results_root>/<timestamp>_<run_name>_<fold>_s<seed>/:
    config.yaml        the exact config used
    git.json           commit of this repo and of PyOmniTS, plus a dirty flag
    metrics.csv        per-epoch train/val loss (also TensorBoard, tb/)
    best.pt            checkpoint with the lowest validation loss
    forecasts_val.npz  t0 and k* quantiles [n, 60, 3] of the best checkpoint on every val issue time
    scores_val.csv     MW scores per focus horizon, all samples and ramp samples (src/eval/metrics.py)
    summary.json       best epoch, best val loss, timings, peak GPU memory, parameter count
With final_test, the same files are written for the test block (final test only).
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from src.utils.repro import (
    REPO_ROOT,
    allowed_splits,
    check_split_access,
    git_info,
    make_run_dir,
    select_device,
    set_seed,
)

PROJECT = yaml.safe_load((REPO_ROOT / "configs" / "project.yaml").read_text())


@dataclass
class Task:
    model: nn.Module
    loaders: dict                                   # split -> iterable of batches (len(), optional set_epoch)
    loss: Callable                                  # (model, batch) -> (mean loss tensor, weight)
    predict: Callable | None = None                 # (model, split) -> (t0, q) on every issue time of split
    evaluate: Callable | None = None                # (split, t0, q) -> scores DataFrame
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------

def build_dummy_task(cfg: dict, final_test: bool, device: torch.device) -> Task:
    """Tiny regression problem on random data, used to check the pipeline end to end (Phase 0)."""
    d = cfg["data"]
    g = torch.Generator().manual_seed(cfg["seed"])
    w = torch.randn(d["n_features"], d["n_targets"], generator=g)
    sizes = {"train": d["n_train"], "val": d["n_val"], "test": d["n_val"]}
    loaders = {}
    for split in allowed_splits(final_test):
        check_split_access(split, final_test)
        x = torch.randn(sizes[split], d["n_features"], generator=g)
        y = x @ w + 0.1 * torch.randn(sizes[split], d["n_targets"], generator=g)
        loaders[split] = DataLoader(TensorDataset(x, y), batch_size=cfg["train"]["batch_size"],
                                    shuffle=(split == "train"), generator=torch.Generator().manual_seed(cfg["seed"]))
    m = cfg["model"]
    model = nn.Sequential(nn.Linear(d["n_features"], m["hidden"]), nn.GELU(), nn.Dropout(m["dropout"]),
                          nn.Linear(m["hidden"], d["n_targets"]))

    def loss(model, batch):
        x, y = (t.to(device) for t in batch)
        return nn.functional.mse_loss(model(x), y), len(x)

    return Task(model=model, loaders=loaders, loss=loss)


_FOLD_CACHE: dict = {}


def fold_data(fold: str, regime: str, device: torch.device, layout: str = "grid"):
    """(store, sample index, batch builder) of one fold and regime; cached within a process (tuning).
    layout "grid": forward-filled 1-min grid (DenseGrid); "native": values + mask (NativeGrid)."""
    from src.data.fastgrid import DenseGrid, NativeGrid
    from src.data.store import REPO_ROOT as R, Store

    key = (fold, regime, str(device), layout)
    if key not in _FOLD_CACHE:
        for k in [k for k in _FOLD_CACHE if k[0] != fold]:   # keep one fold in memory
            del _FOLD_CACHE[k]
        torch.cuda.empty_cache()
        same_fold = [v[0] for v in _FOLD_CACHE.values()]
        store = same_fold[0] if same_fold else Store(fold)
        index = pd.read_parquet(R / "data" / "processed" / fold / "samples.parquet")
        grid = (DenseGrid if layout == "grid" else NativeGrid)(store, store.view(regime), PROJECT, device)
        _FOLD_CACHE[key] = (store, index, grid)
    return _FOLD_CACHE[key]


def build_grid_task(cfg: dict, final_test: bool, device: torch.device) -> Task:
    """iTransformer / PatchTST on the 1-min grid."""
    from src.data.fastgrid import BlockLoader
    from src.eval.metrics import evaluate
    from src.models.grid_models import MODELS
    from src.models.quantile import pinball_loss

    store, index, grid = fold_data(cfg["fold"], cfg["data"]["regime"], device)
    norm = yaml.safe_load((REPO_ROOT / "configs" / "folds" / cfg["fold"] / "normalization.yaml").read_text())
    kn = norm["active_power"]
    m = dict(cfg["model"])
    name = m.pop("name")
    common = dict(context=PROJECT["context_min"], horizon=PROJECT["horizon_min"],
                  kstar_mean=kn["mean"], kstar_std=kn["std"])
    if name == "patchtst":
        assert grid.names == ["active_power"], "PatchTST reads the power history only"
        model = MODELS[name](**common, **m)
    else:                                   # multivariate grid models (every series is an input)
        model = MODELS[name](n_series=len(grid.names), kstar_index=grid.names.index("active_power"), **common, **m)

    t = cfg["train"]
    stride = cfg["data"].get("train_stride", PROJECT["train_issue_stride_min"])
    loaders = {}
    for split in allowed_splits(final_test):
        bs = t["batch_size"] if split == "train" else t.get("eval_batch_size", 1024)
        loaders[split] = BlockLoader(grid, index, split, bs, stride, shuffle=(split == "train"),
                                     seed=cfg["seed"], final_test=final_test)
    max_batches = cfg["data"].get("max_batches_per_epoch")   # smoke tests only
    if max_batches:
        for ld in loaders.values():
            ld.t0_all = ld.t0_all[: max_batches * ld.batch_size * ld.stride]
            ld.set_epoch(0)

    def loss(model, batch):
        q = model(batch["x"])
        return pinball_loss(q, batch["y"], batch["y_mask"]), batch["y_mask"].sum().item()

    @torch.no_grad()
    def predict(model, split):
        model.eval()
        ld = loaders[split]
        ld.set_epoch(0)
        qs = []
        for batch in ld:
            dt = amp_dtype(cfg, device)
            with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
                qs.append(model(batch["x"]).float().cpu())
        return ld.t0.copy(), torch.cat(qs).numpy()

    def evaluate_split(split, t0, q):
        return evaluate(q, t0, store, index, PROJECT)

    return Task(model=model, loaders=loaders, loss=loss, predict=predict, evaluate=evaluate_split,
                info={"series": grid.names, "n_train_issue_times": int(len(loaders["train"].t0_all))})


def build_imts_task(cfg: dict, final_test: bool, device: torch.device) -> Task:
    """HyperIMTS / ReIMTS (GraFITi backbone) on native-rate windows."""
    from src.data.fastgrid import BlockLoader
    from src.eval.metrics import evaluate
    from src.models.imts_models import MODELS
    from src.models.quantile import pinball_loss

    store, index, grid = fold_data(cfg["fold"], cfg["data"]["regime"], device, layout="native")
    norm = yaml.safe_load((REPO_ROOT / "configs" / "folds" / cfg["fold"] / "normalization.yaml").read_text())
    kn = norm["active_power"]
    m = dict(cfg["model"])
    name = m.pop("name")
    model = MODELS[name](n_series=len(grid.names), context=PROJECT["context_min"], horizon=PROJECT["horizon_min"],
                         kstar_index=grid.names.index("active_power"), kstar_mean=kn["mean"], kstar_std=kn["std"],
                         support=grid.support, **m)     # support: this regime's (interval, window) per series (6e)

    t = cfg["train"]
    stride = cfg["data"].get("train_stride", PROJECT["train_issue_stride_min"])
    loaders = {}
    for split in allowed_splits(final_test):
        bs = t["batch_size"] if split == "train" else t.get("eval_batch_size", 256)
        loaders[split] = BlockLoader(grid, index, split, bs, stride, shuffle=(split == "train"),
                                     seed=cfg["seed"], final_test=final_test)
    max_batches = cfg["data"].get("max_batches_per_epoch")   # smoke tests only
    if max_batches:
        for ld in loaders.values():
            ld.t0_all = ld.t0_all[: max_batches * ld.batch_size * ld.stride]
            ld.set_epoch(0)

    def loss(model, batch):
        # training: the authors' objective (ReIMTS: every deepest sub-span's forecast); evaluation: the forecast
        q = model(batch["x"], batch["x_mask"], all_patches=model.training)
        if q.dim() == 4:
            n = q.shape[1]
            y, mask = (batch[k][:, None].expand(-1, n, -1).reshape(-1, q.shape[2]) for k in ("y", "y_mask"))
            return pinball_loss(q.reshape(-1, q.shape[2], 3), y, mask), batch["y_mask"].sum().item()
        return pinball_loss(q, batch["y"], batch["y_mask"]), batch["y_mask"].sum().item()

    @torch.no_grad()
    def predict(model, split):
        model.eval()
        ld = loaders[split]
        ld.set_epoch(0)
        qs = []
        dt = amp_dtype(cfg, device)
        for batch in ld:
            with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
                qs.append(model(batch["x"], batch["x_mask"]).float().cpu())
        return ld.t0.copy(), torch.cat(qs).numpy()

    def evaluate_split(split, t0, q):
        return evaluate(q, t0, store, index, PROJECT)

    return Task(model=model, loaders=loaders, loss=loss, predict=predict, evaluate=evaluate_split,
                info={"series": grid.names, "n_train_issue_times": int(len(loaders["train"].t0_all))})


TASKS = {"dummy": build_dummy_task, "grid": build_grid_task, "imts": build_imts_task}


def amp_dtype(cfg: dict, device: torch.device) -> torch.dtype | None:
    """Autocast dtype of a run, or None when mixed precision is off (config train.mixed_precision / amp_dtype).

    bfloat16 is the default: it has float32's exponent range, so activations cannot overflow. With float16,
    PyOmniTS attention overflowed: FullAttention (and HyperIMTS) form the raw q.k product before dividing by
    sqrt(d), and q.k reached ~1.8e5 > 65504 (float16 max); softmax then gave NaN and runs stopped early
    (Phase 5, first run). The quantile head and the loss run in float32 either way (src/models/quantile.py).
    """
    t = cfg["train"]
    if not t.get("mixed_precision", True) or device.type != "cuda":
        return None
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[t.get("amp_dtype", "bfloat16")]


# --------------------------------------------------------------------------------------
# Loop
# --------------------------------------------------------------------------------------

def run_epoch(task: Task, loader, device, dtype, optimizer=None, scaler=None, scheduler=None,
              accum: int = 1) -> float:
    """Mean loss over one pass of `loader`; trains when an optimizer is given. dtype: autocast dtype or None.
    accum > 1: gradient accumulation, one optimizer step per `accum` batches (the mean of their losses), so
    batches of B / accum give the same update as batches of B, with less memory (train.grad_accum_steps)."""
    training = optimizer is not None
    task.model.train(training)
    total, weight = 0.0, 0.0
    n = len(loader) if training else 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=dtype or torch.float32,
                                                                   enabled=dtype is not None):
            loss, w = task.loss(task.model, batch)
        if training:
            group = min(accum, n - (i // accum) * accum)          # the last group may be shorter
            scaler.scale(loss / group).backward()
            if (i + 1) % accum == 0 or i + 1 == n:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        total += loss.item() * w
        weight += w
    return total / max(weight, 1e-12)


def run(cfg: dict, final_test: bool = False, results_root: Path | None = None, quiet: bool = False) -> dict:
    """Train one configuration on one fold; returns the summary (incl. run_dir)."""
    set_seed(cfg["seed"], deterministic=cfg.get("deterministic", True))
    device = select_device(cfg.get("device", "auto"))
    dtype = amp_dtype(cfg, device)

    run_dir = make_run_dir(f'{cfg["run_name"]}_{cfg["fold"]}', cfg["seed"], root=results_root)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    git = git_info()
    (run_dir / "git.json").write_text(json.dumps(git, indent=2))
    if git["dirty"] and not quiet:
        print("WARNING: uncommitted changes; this run is not reproducible from the commit hash alone.")

    task = TASKS[cfg["task"]](cfg, final_test, device)
    model = task.model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t = cfg["train"]
    accum = int(t.get("grad_accum_steps", 1))
    steps = t["max_epochs"] * -(-len(task.loaders["train"]) // accum)     # optimizer steps
    warmup = max(1, int(t["warmup_frac"] * steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-3, total_iters=warmup),
         torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps - warmup))],
        milestones=[warmup],
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)  # bf16 needs no scaling

    writer = SummaryWriter(run_dir / "tb")
    best_val, best_epoch, bad_epochs, epoch = float("inf"), -1, 0, -1
    stop_reason = "max_epochs"
    start = time.time()
    epoch_seconds = []
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_loss", "lr", "seconds"])
        for epoch in range(t["max_epochs"]):
            e0 = time.time()
            for loader in task.loaders.values():   # rotating training subsample
                if hasattr(loader, "set_epoch"):
                    loader.set_epoch(epoch)
                elif hasattr(getattr(loader, "dataset", None), "set_epoch"):
                    loader.dataset.set_epoch(epoch)
            train_loss = run_epoch(task, task.loaders["train"], device, dtype, optimizer, scaler, scheduler, accum)
            val_loss = run_epoch(task, task.loaders["val"], device, dtype)
            epoch_seconds.append(time.time() - e0)
            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                print(f"epoch {epoch}: non-finite loss (train {train_loss}, val {val_loss}); stopping")
                stop_reason = "non_finite"
                break
            lr = scheduler.get_last_lr()[0]
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("lr", lr, epoch)
            log.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{lr:.3e}", f"{time.time() - start:.1f}"])
            f.flush()
            if not quiet:
                print(f"epoch {epoch:3d}  train {train_loss:.5f}  val {val_loss:.5f}  ({epoch_seconds[-1]:.0f} s)",
                      flush=True)
            if val_loss < best_val:
                best_val, best_epoch, bad_epochs = val_loss, epoch, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "config": cfg}, run_dir / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= t["patience"]:
                    if not quiet:
                        print(f"early stop: no improvement for {t['patience']} epochs")
                    stop_reason = "early_stop"
                    break
    writer.close()
    train_seconds = time.time() - start

    summary = {
        "run_name": cfg["run_name"],
        "fold": cfg["fold"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs_run": epoch + 1,
        "stop_reason": stop_reason,
        "seconds": round(train_seconds, 1),
        "seconds_per_epoch": round(float(np.mean(epoch_seconds)), 2) if epoch_seconds else None,
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None,
        "device": str(device),
        "mixed_precision": str(dtype).replace("torch.", "") if dtype is not None else False,
        "n_params": sum(p.numel() for p in model.parameters()),
        "final_test": final_test,
        **task.info,
    }

    if task.predict is not None and best_epoch >= 0:
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])
        from src.eval.metrics import save_forecasts
        for split in allowed_splits(final_test):
            if split == "train":
                continue
            t0, q = task.predict(model, split)
            save_forecasts(run_dir / f"forecasts_{split}.npz", t0, q)
            scores = task.evaluate(split, t0, q)
            scores.to_csv(run_dir / f"scores_{split}.csv", index=False)
            allh = scores[(scores.subset == "all") & (scores.horizon.astype(str) == "all")].iloc[0]
            summary[f"{split}_rmse_mw_all"] = float(allh.rmse_mw)
            summary[f"{split}_pinball_kstar_all"] = float(allh.pinball_kstar)

    summary["run_dir"] = str(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not quiet:
        print(f"run saved to {run_dir}")
    return summary
