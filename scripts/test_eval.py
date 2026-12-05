"""Final evaluation on the held-out test blocks of the three folds.

    uv run python scripts/test_eval.py --check         # no test access: reload every checkpoint, re-predict the
                                                       # validation block, compare with the saved forecasts
    uv run python scripts/test_eval.py --final-test    # the test evaluation (09_test.sh)
    options: --models hyperimts reimts  --regimes native  --folds fold2

Every model x regime x fold of the report is evaluated (results/runs/), from the best checkpoint (best.pt) of its run, with the settings saved in its config.yaml.
Nothing is retrained, retuned or reselected: each fold's model scores that fold's test block (the 5 months
after its validation block).

Before the test block is read, each checkpoint re-predicts its validation block; the forecasts must match the
saved ones (forecasts_val.npz, max |difference| <= 2e-3 in k*) and give the same validation RMSE. A mismatch
stops that run (wrong checkpoint or settings) instead of producing test scores.

Smart persistence is rerun with the test block: the same per-horizon choice on the validation block and the
same training-block quantile offsets (checked against its validation run).

Output (results/test/, not in git):
    <model>/<regime>/<source run name>/   forecasts_test.npz, scores_test.csv, scores_test_sky.csv,
                                          summary.json (source run, validation check, test scores, git)
    smart_persistence/all/<run>/          the rerun with the test block (also its *_val files)
    val_check.csv                         one row per run of the last call (both modes)
    FINAL_TEST.md                         date, commit and runs of the first --final-test call
Resumable: a run whose summary.json exists is skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from pvcompare import REPO_ROOT, STUDY_ROOT  # noqa: E402
import pvcompare.models  # noqa: E402,F401  (registers TSMixer and Crossformer)
from pvcompare.runner import _free_gpu  # noqa: E402
from pvcompare.selection import latest_finished, selected_runs  # noqa: E402
from pvcompare.sky import evaluate_by_class  # noqa: E402
from src.data.splits import fold_names  # noqa: E402
from src.eval.metrics import load_forecasts, save_forecasts  # noqa: E402
from src.training import PROJECT, TASKS  # noqa: E402
from src.utils.repro import git_info, select_device, set_seed  # noqa: E402

TRAINED = ["itransformer", "tsmixer", "crossformer", "hyperimts", "reimts"]
RESULTS = STUDY_ROOT / "results"
OUT = RESULTS / "test"
TOL_KSTAR = 2e-3        # max |re-predicted - saved| validation quantile (k*); bf16 kernels may differ slightly
TOL_RMSE_MW = 0.05


def _log(msg: str) -> None:
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _all_rmse(scores: pd.DataFrame) -> float:
    r = scores[(scores.subset == "all") & (scores.horizon.astype(str) == "all")].iloc[0]
    return float(r.rmse_mw)


def _all_pinball(scores: pd.DataFrame) -> float:
    r = scores[(scores.subset == "all") & (scores.horizon.astype(str) == "all")].iloc[0]
    return float(r.pinball_kstar)


def evaluate_run(src: Path, final_test: bool, device) -> dict:
    """Validation check of one trained run and (final_test) its test scores; returns a summary row."""
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    fold = cfg["fold"]
    set_seed(cfg["seed"], deterministic=cfg.get("deterministic", True))
    task = TASKS[cfg["task"]](cfg, final_test, device)
    model = task.model.to(device)
    ck = torch.load(src / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    start = time.time()

    t0v, qv = task.predict(model, "val")
    t0s, qs = load_forecasts(src / "forecasts_val.npz")
    same_t0 = len(t0v) == len(t0s) and bool(np.all(t0v == t0s))
    diff = float(np.abs(qv - qs).max()) if same_t0 else float("inf")
    val_rmse = _all_rmse(task.evaluate("val", t0v, qv))
    saved = json.loads((src / "summary.json").read_text())["val_rmse_mw_all"]
    row = {"source_run": src.name, "fold": fold, "best_epoch": ck.get("epoch"),
           "val_max_abs_diff_kstar": diff, "val_rmse_saved": round(saved, 3), "val_rmse_repredicted": round(val_rmse, 3)}
    row["val_check"] = bool(same_t0 and diff <= TOL_KSTAR and abs(val_rmse - saved) <= TOL_RMSE_MW)
    if not row["val_check"]:
        raise RuntimeError(f"validation check failed for {src.name}: {row}")

    if final_test:
        t0, q = task.predict(model, "test")
        store, index = _store_index(fold, cfg)
        scores = task.evaluate("test", t0, q)
        row.update(test_rmse_mw_all=_all_rmse(scores), test_pinball_kstar_all=_all_pinball(scores),
                   n_test_issue_times=int(len(t0)))
        row["_out"] = (t0, q, scores, evaluate_by_class(q, t0, store, index, PROJECT))
    row["seconds"] = round(time.time() - start, 1)
    del task, model
    return row


def _store_index(fold: str, cfg: dict):
    from src.training import _FOLD_CACHE
    cached = [v for k, v in _FOLD_CACHE.items() if k[0] == fold]
    if cached:
        return cached[0][0], cached[0][1]
    from src.data.store import Store
    return Store(fold), pd.read_parquet(REPO_ROOT / "data" / "processed" / fold / "samples.parquet")


def write_run(out_dir: Path, row: dict, src: Path) -> None:
    t0, q, scores, sky = row.pop("_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_forecasts(out_dir / "forecasts_test.npz", t0, q)
    scores.to_csv(out_dir / "scores_test.csv", index=False)
    sky.to_csv(out_dir / "scores_test_sky.csv", index=False)
    for f in ("config.yaml",):
        (out_dir / f).write_text((src / f).read_text())
    summ = {**row, "source_run_dir": str(src), "evaluated": dt.datetime.now().isoformat(timespec="seconds"),
            "git": git_info()}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))


def smart_persistence(folds: list[str]) -> list[dict]:
    """Rerun smart persistence with the test block; its validation RMSE must equal the original run's."""
    spec = importlib.util.spec_from_file_location("sp_runner", REPO_ROOT / "scripts" / "smart_persistence_fold.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    root = OUT / "smart_persistence" / "all"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in folds:
        orig = latest_finished(RESULTS / "runs" / "smart_persistence" / "all", f)
        done = [d for d in sorted(root.glob(f"*_{f}_s0")) if (d / "scores_test_sky.csv").exists()]
        if done:
            _log(f"smart_persistence {f}: finished earlier ({done[-1].name}), skipping")
            continue
        d = sp.run_fold(f, final_test=True, results_root=root)
        s = json.loads((d / "summary.json").read_text())
        saved = json.loads((orig / "summary.json").read_text())["val_rmse_mw_all"]
        ok = abs(s["val_rmse_mw_all"] - saved) <= 1e-6
        rows.append({"model": "smart_persistence", "regime": "all", "fold": f, "source_run": orig.name,
                     "val_rmse_saved": round(saved, 3), "val_rmse_repredicted": round(s["val_rmse_mw_all"], 3),
                     "val_check": ok, "test_rmse_mw_all": s["test_rmse_mw_all"]})
        if not ok:
            raise RuntimeError(f"smart persistence {f}: validation RMSE {s['val_rmse_mw_all']} != {saved}")
        store, index = _store_index(f, {})
        t0, q = load_forecasts(d / "forecasts_test.npz")
        evaluate_by_class(q, t0, store, index, PROJECT).to_csv(d / "scores_test_sky.csv", index=False)
        _log(f"smart_persistence {f}: test RMSE {s['test_rmse_mw_all']:.1f} MW -> {d}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validation check only; the test blocks are not read")
    mode.add_argument("--final-test", action="store_true", help="score the test blocks")
    p.add_argument("--models", nargs="+", choices=["smart_persistence", *TRAINED])
    p.add_argument("--regimes", nargs="+")
    p.add_argument("--folds", nargs="+", choices=fold_names())
    a = p.parse_args()
    folds = a.folds or fold_names()
    models = a.models or ["smart_persistence", *TRAINED]
    device = select_device("auto")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    rows, failed = [], []
    if a.final_test and "smart_persistence" in models:
        try:
            rows += smart_persistence(folds)
        except Exception:
            traceback.print_exc()
            failed.append("smart_persistence")
    runs = selected_runs(RESULTS, [m for m in models if m in TRAINED], folds)
    _log(f"{'TEST' if a.final_test else 'validation check'}: {len(runs)} runs")
    last = None
    for (m, r, f), src in sorted(runs.items(), key=lambda kv: (TRAINED.index(kv[0][0]), kv[0][1], kv[0][2])):
        if a.regimes and r not in a.regimes:
            continue
        if last is not None and last != (m, r):
            _free_gpu()
        last = (m, r)
        out_dir = OUT / m / r / src.name
        if a.final_test and (out_dir / "summary.json").exists():
            _log(f"{m} {r} {f}: finished earlier, skipping")
            continue
        try:
            row = evaluate_run(src, a.final_test, device)
        except Exception:
            traceback.print_exc()
            failed.append(f"{m} {r} {f}")
            _free_gpu()
            continue
        if a.final_test:
            write_run(out_dir, row, src)
        msg = f"{m} {r} {f}: validation check ok (max diff {row['val_max_abs_diff_kstar']:.1e}, RMSE {row['val_rmse_repredicted']:.2f} MW)"
        if a.final_test:
            msg += f"; test RMSE {row['test_rmse_mw_all']:.1f} MW"
        _log(msg + f" [{row['seconds']:.0f} s]")
        rows.append({"model": m, "regime": r, **row})

    if rows:
        pd.DataFrame(rows).to_csv(OUT / "val_check.csv", index=False)
    if a.final_test:
        f = OUT / "FINAL_TEST.md"
        if not f.exists():
            g = git_info()
            f.write_text(f"# Final test evaluation\n\nFirst run {dt.datetime.now():%Y-%m-%d %H:%M} at commit "
                         f"`{g['commit'][:7]}`{' (uncommitted changes)' if g['dirty'] else ''}.\nThe compared settings "
                         "(every run's config.yaml) were fixed before the test blocks were read.\n")
    _log(f"finished after {(time.time() - started) / 3600:.2f} h")
    if failed:
        _log(f"FAILED: {', '.join(failed)}")
        sys.exit(1)
    _log("all runs finished")


if __name__ == "__main__":
    main()
