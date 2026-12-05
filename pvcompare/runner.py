"""Every run of one model: (tuning per regime, then) one training run per regime x fold. Resumable.

Layout (under results/, or a smoke-test folder with smoke=True; pvcompare.results_root):
    tuning/<model>/<regime>/trials.csv            one row per finished (or failed) tuning trial
    tuning/<model>/<regime>/<stamp>_..._fold1_s0/  the trial runs
    runs/<model>/<regime>/<stamp>_<model>_<regime>_<fold>_s0/   final runs (files: src/training.py), plus
        scores_val_sky.csv                         scores per sky class (pvcompare/sky.py)
tuned settings: configs/tuned/<model>_<regime>.yaml

Resuming: a tuning trial already in trials.csv is not rerun, and a final run is skipped when a finished run
(summary.json with validation scores) with the same model and training settings exists. An unfinished run
directory (left by a crash) is moved to runs/<model>/<regime>/_incomplete/ before the run starts again.
A failed run is reported and the next one still runs; the exit status is 1 if any failed.
"""

from __future__ import annotations

import pvcompare  # noqa: F401

import copy
import datetime as dt
import gc
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from pvcompare import REPO_ROOT, STUDY_ROOT, results_root
import pvcompare.models  # noqa: F401  (registers TSMixer, Crossformer)
from src.data.splits import fold_names
from src.utils.repro import git_info

SMOKE = dict(trials=2, tune_epochs=1, final_epochs=1, max_batches=20)


def load_spec(model: str) -> dict:
    return yaml.safe_load((STUDY_ROOT / "configs" / f"{model}.yaml").read_text())


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def regime_config(spec: dict, regime: str) -> dict:
    """The plain run config of one regime (spec without the study-level keys)."""
    cfg = {k: copy.deepcopy(v) for k, v in spec.items() if k not in ("regimes", "tuning", "search", "regime_overrides")}
    cfg = _merge(cfg, (spec.get("regime_overrides") or {}).get(regime, {}))
    cfg["data"] = dict(cfg.get("data") or {}, regime=regime)
    cfg["run_name"] = f'{spec["run_name"]}_{regime}'
    return cfg


def _free_gpu():
    from src import training
    training._FOLD_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _log(msg: str):
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Tuning (random search)
# --------------------------------------------------------------------------------------

def draw_trials(base: dict, space: dict, n: int, seed: int) -> list[dict]:
    """Trial 0 = `base`; then distinct uniform draws from `space` with a fixed generator (all drawn up front,
    so a resumed search runs the same trials)."""
    rng = np.random.default_rng(seed)
    trials = [{k: base[k] for k in space}]
    seen = {json.dumps(trials[0], sort_keys=True)}
    for _ in range(10_000):
        if len(trials) >= n:
            break
        t = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = json.dumps(t, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(t)
    return trials


def tune(spec: dict, regime: str, root: Path, tuned_path: Path, smoke: bool) -> dict | None:
    from src.training import run

    tun = spec["tuning"]
    n_trials = SMOKE["trials"] if smoke else tun["trials"]
    base = regime_config(spec, regime)
    tdir = root / "tuning" / spec["run_name"] / regime
    tdir.mkdir(parents=True, exist_ok=True)
    log_path = tdir / "trials.csv"
    done = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    trials = draw_trials(base["model"], spec["search"], n_trials, base["seed"])
    for i, params in enumerate(trials):
        key = json.dumps(params, sort_keys=True)
        if len(done) and ((done.trial == i) & (done.params == key)).any():
            _log(f"tune {regime} trial {i:2d}: already done, skipping")
            continue
        tc = copy.deepcopy(base)
        tc["model"].update(params)
        tc["fold"] = tun["fold"]
        tc["run_name"] = f'{base["run_name"]}_tune_t{i:02d}'
        tc["train"]["max_epochs"] = SMOKE["tune_epochs"] if smoke else tun["max_epochs"]
        if smoke:
            tc["data"]["max_batches_per_epoch"] = SMOKE["max_batches"]
        _log(f"tune {regime} trial {i:2d}: {params}")
        row = {"trial": i, "params": key, **params}
        try:
            s = run(tc, final_test=False, results_root=tdir, quiet=True)
            row.update(val_loss=s["best_val_loss"], val_rmse_mw_all=s.get("val_rmse_mw_all"),
                       best_epoch=s.get("best_epoch"), seconds=s["seconds"], stop_reason=s.get("stop_reason", ""),
                       n_params=s.get("n_params"), peak_gpu_mem_mb=s.get("peak_gpu_mem_mb"), run_dir=s["run_dir"],
                       error="")
            _log(f"    val loss {s['best_val_loss']:.5f}, RMSE {s.get('val_rmse_mw_all', float('nan')):.1f} MW, "
                 f"{s['seconds'] / 60:.1f} min")
        except Exception as e:     # e.g. out of memory: a trial with no result (recorded, not retried)
            traceback.print_exc()
            row.update(val_loss=float("inf"), error=repr(e)[:300])
            _free_gpu()
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(log_path, index=False)

    ok = done[np.isfinite(done.val_loss.astype(float))]
    if ok.empty:
        _log(f"tune {regime}: no trial finished")
        return None
    best = ok.loc[ok.val_loss.astype(float).idxmin()]
    final = copy.deepcopy(base)
    final["model"].update(json.loads(best.params))
    final.pop("fold", None)
    git = git_info()
    header = (f"# Generated by pvcompare/runner.py on {dt.date.today()} at commit {git['commit'][:7]}"
              f"{' (uncommitted changes)' if git['dirty'] else ''}.\n"
              f"# Best of {len(ok)} trials on {tun['fold']}, regime {regime} (seed {base['seed']}): trial "
              f"{int(best.trial)}, validation pinball loss {float(best.val_loss):.5f} (k*).\n"
              f"# Trials: {log_path.relative_to(STUDY_ROOT) if log_path.is_relative_to(STUDY_ROOT) else log_path}. "
              f"Used unchanged on every fold.\n")
    tuned_path.parent.mkdir(parents=True, exist_ok=True)
    tuned_path.write_text(header + yaml.safe_dump(final, sort_keys=False))
    _log(f"tune {regime}: best trial {int(best.trial)} (val loss {float(best.val_loss):.5f}) -> {tuned_path}")
    return final


# --------------------------------------------------------------------------------------
# Final runs
# --------------------------------------------------------------------------------------

def finished_run(rdir: Path, fold: str, cfg: dict) -> Path | None:
    """Latest finished run of `fold` in rdir trained with cfg's model and train settings."""
    for d in sorted(rdir.glob(f"*_{fold}_s{cfg['seed']}"), reverse=True):
        try:
            s = json.loads((d / "summary.json").read_text())
            c = yaml.safe_load((d / "config.yaml").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if "val_rmse_mw_all" in s and c.get("model") == cfg["model"] and \
                {k: v for k, v in c["train"].items() if k != "max_epochs"} == \
                {k: v for k, v in cfg["train"].items() if k != "max_epochs"}:
            return d
    return None


def _set_aside_incomplete(rdir: Path, fold: str, seed: int):
    for d in rdir.glob(f"*_{fold}_s{seed}"):
        if not (d / "summary.json").exists():
            dest = rdir / "_incomplete" / d.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), dest)
            _log(f"moved unfinished run {d.name} to {dest.parent}")


def sky_scores(run_dir: Path, fold: str) -> None:
    """scores_val_sky.csv of a finished run (from its saved validation forecasts)."""
    from pvcompare.sky import evaluate_by_class
    from src.data.store import Store
    from src.eval.metrics import load_forecasts
    from src.training import _FOLD_CACHE, PROJECT

    out = run_dir / "scores_val_sky.csv"
    if out.exists() or not (run_dir / "forecasts_val.npz").exists():
        return
    cached = [v for k, v in _FOLD_CACHE.items() if k[0] == fold]
    store, index = (cached[0][0], cached[0][1]) if cached else (
        Store(fold), pd.read_parquet(REPO_ROOT / "data" / "processed" / fold / "samples.parquet"))
    t0, q = load_forecasts(run_dir / "forecasts_val.npz")
    evaluate_by_class(q, t0, store, index, PROJECT).to_csv(out, index=False)


def final_runs(cfg: dict, rdir: Path, folds: list[str], smoke: bool, label: str, failed: list[str]) -> None:
    """One training run of cfg per fold into rdir (finished runs skipped; failures appended to `failed`)."""
    from src.training import run

    rdir.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        fc = copy.deepcopy(cfg)
        fc["fold"] = fold
        if smoke:
            fc["train"]["max_epochs"] = SMOKE["final_epochs"]
            fc["data"]["max_batches_per_epoch"] = SMOKE["max_batches"]
        done = finished_run(rdir, fold, fc)
        if done is not None:
            _log(f"{label} {fold}: finished earlier ({done.name}), skipping")
            sky_scores(done, fold)
            continue
        _set_aside_incomplete(rdir, fold, fc["seed"])
        _log(f"{label} {fold}: training")
        t0 = time.time()
        try:
            s = run(fc, final_test=False, results_root=rdir)
            sky_scores(Path(s["run_dir"]), fold)
            _log(f"{label} {fold}: done in {(time.time() - t0) / 60:.1f} min; best epoch {s['best_epoch']} "
                 f"({s['stop_reason']}), val RMSE {s.get('val_rmse_mw_all', float('nan')):.1f} MW, "
                 f"pinball {s['best_val_loss']:.5f}")
        except Exception:
            traceback.print_exc()
            _log(f"{label} {fold}: FAILED")
            failed.append(f"{label} {fold}")
            _free_gpu()


def run_model(model: str, smoke: bool = False, regimes: list[str] | None = None,
              folds: list[str] | None = None) -> int:
    spec = load_spec(model)
    root = results_root(smoke)
    tuned_dir = root / "tuned" if smoke else STUDY_ROOT / "configs" / "tuned"
    folds = folds or (["fold1"] if smoke else fold_names())
    failed, t_start = [], time.time()
    _log(f"{model}: regimes {spec['regimes']}, folds {folds}{' (SMOKE)' if smoke else ''}; results under {root}")
    if git_info()["dirty"]:
        _log("WARNING: uncommitted changes to tracked files; runs are not reproducible from the commit alone")

    for regime in regimes or spec["regimes"]:
        _free_gpu()
        if "search" in spec:
            tuned_path = tuned_dir / f"{model}_{regime}.yaml"
            n_trials = SMOKE["trials"] if smoke else spec["tuning"]["trials"]
            trials_csv = root / "tuning" / model / regime / "trials.csv"
            if tuned_path.exists() and trials_csv.exists() and len(pd.read_csv(trials_csv)) >= n_trials:
                _log(f"tune {regime}: finished earlier ({tuned_path})")
                cfg = yaml.safe_load(tuned_path.read_text())
            else:
                _log(f"tune {regime}: {n_trials} trials on {spec['tuning']['fold']}")
                cfg = tune(spec, regime, root, tuned_path, smoke)
            if cfg is None:
                failed.append(f"{regime} tuning")
                continue
            _free_gpu()
        else:
            cfg = regime_config(spec, regime)

        rdir = root / "runs" / model / regime
        final_runs(cfg, rdir, folds, smoke, regime, failed)

    _log(f"{model}: finished after {(time.time() - t_start) / 3600:.2f} h")
    if failed:
        _log("FAILED: " + ", ".join(failed) + " (rerun the same script to retry only these)")
        return 1
    _log("all runs finished")
    return 0
