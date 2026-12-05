#!/usr/bin/env bash
# iTransformer: tune on fold 1 for regimes (i) and (ii) (10 trials x 10 epochs each), then train on folds 1-3 in each regime.
# Rerun the same command after a crash: finished runs are skipped. Output: logs/02_itransformer_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 02_itransformer uv run python scripts/run_model.py --model itransformer "$@"
