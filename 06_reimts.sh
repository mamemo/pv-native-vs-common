#!/usr/bin/env bash
# ReIMTS (tuned settings, support embedding on, batch 16 x 2 accumulated): folds 1-3 in regimes (i), (ii), (iii).
# Rerun the same command after a crash: finished runs are skipped. Output: logs/06_reimts_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 06_reimts uv run python scripts/run_model.py --model reimts "$@"
