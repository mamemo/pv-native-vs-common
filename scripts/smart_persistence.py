"""Smart persistence on every fold (no training; it does not read the covariates, so it is the same in
every regime). Resumable: a fold with a finished run is skipped.

    uv run python scripts/smart_persistence.py [--smoke]

Per fold: the k* estimate (last value, 5- or 15-min mean) is chosen per horizon on the validation block,
and the quantile offsets come from that choice's errors on the training block (src/models/persistence.py).
Writes results/runs/smart_persistence/all/<stamp>_smart_persistence_<fold>_s0/.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvcompare import REPO_ROOT, results_root  # noqa: E402
from pvcompare.runner import sky_scores  # noqa: E402
from src.data.splits import fold_names  # noqa: E402

spec = importlib.util.spec_from_file_location("sp_runner", REPO_ROOT / "scripts" / "smart_persistence_fold.py")
sp_runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp_runner)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="fold 1 only, results/_smoke/")
    a = p.parse_args()
    root = results_root(a.smoke) / "runs" / "smart_persistence" / "all"
    root.mkdir(parents=True, exist_ok=True)
    for fold in ["fold1"] if a.smoke else fold_names():
        done = [d for d in sorted(root.glob(f"*_{fold}_s0")) if (d / "summary.json").exists()]
        if done:
            print(f"{fold}: finished earlier ({done[-1].name}), skipping", flush=True)
            sky_scores(done[-1], fold)
            continue
        d = sp_runner.run_fold(fold, final_test=False, results_root=root)
        sky_scores(d, fold)


if __name__ == "__main__":
    main()
