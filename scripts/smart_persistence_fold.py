"""Smart persistence on every walk-forward fold (no training).

    uv run python scripts/smart_persistence.py                 # all folds
    uv run python scripts/smart_persistence.py --fold fold2

Per fold: the k*-estimate variant (last value, 5- or 15-min mean) is chosen per horizon on the
validation block; quantile offsets come from that choice's errors on the training block. Writes
results/<stamp>_smart_persistence_<fold>_s0/ with persistence.yaml (choice and offsets),
variants_val.csv (validation RMSE of each variant per horizon), forecasts_val.npz, scores_val.csv
and summary.json. The test block is read only with --final-test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import fold_names  # noqa: E402
from src.data.store import REPO_ROOT, Store  # noqa: E402
from src.eval.metrics import evaluate, save_forecasts, target_arrays  # noqa: E402
from src.models import persistence as sp  # noqa: E402
from src.utils.repro import allowed_splits, check_split_access, git_info, make_run_dir  # noqa: E402

PROJECT = yaml.safe_load((REPO_ROOT / "configs" / "project.yaml").read_text())


def run_fold(fold: str, final_test: bool, results_root: Path | None) -> Path:
    start = time.time()
    store = Store(fold)
    index = pd.read_parquet(REPO_ROOT / "data" / "processed" / fold / "samples.parquet")
    hor, thr = PROJECT["horizon_min"], PROJECT["solar_elevation_threshold_deg"]

    blocks = {}
    for split in allowed_splits(final_test):
        check_split_access(split, final_test)
        t0 = index.loc[index.block == split, "t0"].to_numpy(np.int64)   # every minute, also in train
        blocks[split] = (t0, sp.kstar_estimates(store, t0), target_arrays(store, t0, hor, thr))

    choice, table = sp.choose_variants(blocks["val"][1], blocks["val"][2])
    point_train = sp.point_forecast(blocks["train"][1], choice)
    eq = sp.error_quantiles(point_train, blocks["train"][2])

    cfg = {"run_name": "smart_persistence", "fold": fold, "seed": 0, "variants": sp.VARIANTS,
           "choice_by": "validation RMSE (MW) per horizon", "quantiles_from": "training-block k* errors"}
    run_dir = make_run_dir(f"smart_persistence_{fold}", 0, root=results_root)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "git.json").write_text(json.dumps(git_info(), indent=2))
    (run_dir / "persistence.yaml").write_text(yaml.safe_dump({
        "choice": {h + 1: c for h, c in enumerate(choice)},
        "error_q10": {h + 1: round(float(v), 5) for h, v in enumerate(eq[0])},
        "error_q90": {h + 1: round(float(v), 5) for h, v in enumerate(eq[1])},
    }, sort_keys=False))
    pd.DataFrame({"horizon": np.arange(1, hor + 1), **{f"rmse_mw_{k}": v for k, v in table.items()},
                  "chosen": choice}).to_csv(run_dir / "variants_val.csv", index=False)

    summary = {"run_name": "smart_persistence", "fold": fold, "final_test": final_test,
               "choice_counts": pd.Series(choice).value_counts().to_dict()}
    for split in allowed_splits(final_test):
        if split == "train":
            continue
        t0, est, _ = blocks[split]
        q = sp.quantile_forecast(sp.point_forecast(est, choice), eq)
        save_forecasts(run_dir / f"forecasts_{split}.npz", t0, q)
        scores = evaluate(q, t0, store, index, PROJECT)
        scores.to_csv(run_dir / f"scores_{split}.csv", index=False)
        allh = scores[(scores.subset == "all") & (scores.horizon.astype(str) == "all")].iloc[0]
        summary[f"{split}_rmse_mw_all"] = float(allh.rmse_mw)
        summary[f"{split}_pinball_kstar_all"] = float(allh.pinball_kstar)
        summary["best_val_loss" if split == "val" else f"{split}_loss"] = float(allh.pinball_kstar)
    summary["seconds"] = round(time.time() - start, 1)
    summary["run_dir"] = str(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{fold}: choice {summary['choice_counts']}, val RMSE (all horizons) "
          f"{summary['val_rmse_mw_all']:.1f} MW -> {run_dir}")
    return run_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold", choices=fold_names(), help="one fold (default: all)")
    p.add_argument("--results-root", type=Path)
    p.add_argument("--final-test", action="store_true", help="also score the test block (final test only)")
    a = p.parse_args()
    for fold in [a.fold] if a.fold else fold_names():
        run_fold(fold, a.final_test, a.results_root)


if __name__ == "__main__":
    main()
