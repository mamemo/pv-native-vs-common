"""Every run of one model (tuning per regime for the grid baselines, then 3 folds x each regime).

    uv run python scripts/run_model.py --model itransformer          # full
    uv run python scripts/run_model.py --model reimts --smoke        # tiny budgets, fold 1, results/_smoke/
    uv run python scripts/run_model.py --model hyperimts --regimes native --folds fold2

Models and their regimes: configs/<model>.yaml. Resumable (see pvcompare/runner.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvcompare.runner import run_model  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=["itransformer", "tsmixer", "crossformer", "hyperimts", "reimts"])
    p.add_argument("--smoke", action="store_true", help="2 trials x 1 epoch x 20 batches, fold 1 only")
    p.add_argument("--regimes", nargs="+", help="only these regimes")
    p.add_argument("--folds", nargs="+", help="only these folds")
    a = p.parse_args()
    sys.exit(run_model(a.model, a.smoke, a.regimes, a.folds))


if __name__ == "__main__":
    main()
