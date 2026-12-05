"""Efficiency profile of every model in every regime it is trained on (fold 1, the settings of its final runs).

    uv run python scripts/efficiency.py [--smoke]

Measured here, on validation windows of fold 1 (bfloat16 autocast, as in training):
    n_params            trainable parameters
    gflops_per_sample   forward pass FLOPs per forecast (torch FlopCounterMode; counts matrix products and
                        convolutions, so element-wise and scatter operations are left out)
    obs_per_window      mean number of observed input values per window (non-zero mask entries)
    latency_ms_1        forward pass of one window (median of 50, after 10 warm-ups)
    throughput_per_s    forecasts per second at the evaluation batch size
    train_ms_per_step   one optimizer step at the training batch size (incl. gradient accumulation)
    train_peak_mb       peak GPU memory of a training step
Taken from the final runs (results/runs/; all folds): seconds per epoch, epochs run, total training hours.
Writes results/efficiency/efficiency.csv. A setting that fails (e.g. out of memory) is recorded as such.
Smart persistence needs no GPU and is listed with its CPU time.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from pvcompare import STUDY_ROOT, results_root  # noqa: E402
from pvcompare.runner import load_spec, regime_config, _free_gpu  # noqa: E402
from pvcompare.selection import run_dir  # noqa: E402
import pvcompare.models  # noqa: E402,F401
from src.training import TASKS, amp_dtype  # noqa: E402
from src.utils.repro import select_device, set_seed  # noqa: E402

MODELS = ["itransformer", "tsmixer", "crossformer", "hyperimts", "reimts"]


def final_config(model: str, regime: str, smoke: bool = False) -> dict:
    tuned = (results_root(True) / "tuned" if smoke else STUDY_ROOT / "configs" / "tuned") / f"{model}_{regime}.yaml"
    spec = load_spec(model)
    if "search" in spec:
        if not tuned.exists():
            raise FileNotFoundError(f"{tuned.name} missing (run the model's script first)")
        return yaml.safe_load(tuned.read_text())
    return regime_config(spec, regime)


def forward(task, model, batch):
    if "x_mask" in batch:
        return model(batch["x"], batch["x_mask"])
    return model(batch["x"])


def profile(cfg: dict, device) -> dict:
    set_seed(0)
    cfg = dict(cfg, fold="fold1")
    task = TASKS[cfg["task"]](cfg, False, device)
    model = task.model.to(device)
    dtype = amp_dtype(cfg, device)
    ac = lambda: torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None)  # noqa: E731
    out = {"n_params": sum(p.numel() for p in model.parameters())}
    val = task.loaders["val"]
    val.set_epoch(0)
    g = torch.Generator().manual_seed(0)
    pos_all = val.pos[torch.randperm(len(val.pos), generator=g).to(val.pos.device)]
    grid = val.grid

    model.eval()
    b1 = grid.batch(pos_all[:1])
    with FlopCounterMode(display=False) as fc, ac():   # not under no_grad: its module tracker needs autograd
        forward(task, model, b1)
    out["gflops_per_sample"] = round(fc.get_total_flops() / 1e9, 4)
    with torch.no_grad():
        bm = grid.batch(pos_all[:256])
        if "x_mask" in bm:
            out["obs_per_window"] = round(float(bm["x_mask"].float().sum((1, 2)).mean()), 1)
        lat = []
        for i in range(60):
            b = grid.batch(pos_all[i:i + 1])
            torch.cuda.synchronize()
            t = time.perf_counter()
            with ac():
                forward(task, model, b)
            torch.cuda.synchronize()
            if i >= 10:
                lat.append((time.perf_counter() - t) * 1000)
        out["latency_ms_1"] = round(statistics.median(lat), 2)
        bs = val.batch_size
        n_b = min(10, len(pos_all) // bs)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for i in range(n_b):
            with ac():
                forward(task, model, grid.batch(pos_all[i * bs:(i + 1) * bs]))
        torch.cuda.synchronize()
        out["throughput_per_s"] = round(n_b * bs / (time.perf_counter() - t))

    tr = task.loaders["train"]
    tr.set_epoch(0)
    accum = int(cfg["train"].get("grad_accum_steps", 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(13):
        torch.cuda.synchronize()
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for j in range(accum):
            k = (step * accum + j) * tr.batch_size
            batch = tr.grid.batch(tr.pos[k:k + tr.batch_size])
            with ac():
                loss, _ = task.loss(model, batch)
            (loss / accum).backward()
        opt.step()
        torch.cuda.synchronize()
        if step >= 3:
            times.append((time.perf_counter() - t) * 1000)
    out["train_ms_per_step"] = round(statistics.median(times), 1)
    out["train_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    del task, model, opt
    _free_gpu()
    return out


def run_costs(root: Path, model: str, regime: str, smoke: bool = False) -> dict:
    rows = []
    for d in sorted(run_dir(root, model, regime, smoke).glob("*_s0")):
        f = d / "summary.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    if not rows:
        return {}
    last = {r["fold"]: r for r in rows}           # latest run per fold
    v = list(last.values())
    return {"folds_done": len(v), "s_per_epoch_mean": round(float(np.mean([r["seconds_per_epoch"] for r in v])), 1),
            "epochs_run_mean": round(float(np.mean([r["epochs_run"] for r in v])), 1),
            "train_hours_total": round(sum(r["seconds"] for r in v) / 3600, 2),
            "run_peak_mb": max(r.get("peak_gpu_mem_mb") or 0 for r in v)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="profile the smoke test's settings ($PVC_SMOKE_ROOT)")
    a = p.parse_args()
    device = select_device("auto")
    root = results_root(a.smoke)
    rows = []
    sp = sorted((root / "runs" / "smart_persistence" / "all").glob("*_s0/summary.json"))
    if sp:
        rows.append({"model": "smart_persistence", "regime": "all", "n_params": 0,
                     "cpu_seconds_per_fold": round(float(np.mean([json.loads(f.read_text())["seconds"] for f in sp])), 1)})
    for m in MODELS:
        for regime in load_spec(m)["regimes"]:
            row = {"model": m, "regime": regime}
            try:
                row.update(profile(final_config(m, regime, a.smoke), device))
            except Exception as e:
                row["error"] = repr(e)[:200]
                _free_gpu()
            row.update(run_costs(root, m, regime, a.smoke))
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    out = root / "efficiency" / "efficiency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"-> {out}")
    if "error" in df and df.error.notna().any():
        sys.exit(f"profiling failed for: {', '.join(df.model[df.error.notna()] + ' ' + df.regime[df.error.notna()])}")


if __name__ == "__main__":
    main()
