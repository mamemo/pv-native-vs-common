#!/usr/bin/env bash
# TSMixer: tune on fold 1 for regimes (i) and (ii) (10 trials x 10 epochs each), then train on folds 1-3 in each regime.
# Rerun the same command after a crash: finished runs are skipped. Output: logs/03_tsmixer_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 03_tsmixer uv run python scripts/run_model.py --model tsmixer "$@"
