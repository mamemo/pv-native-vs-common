#!/usr/bin/env bash
# HyperIMTS (tuned settings, temporal-support embedding on): train on folds 1-3 in regimes (i), (ii), (iii).
# Rerun the same command after a crash: finished runs are skipped. Output: logs/05_hyperimts_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 05_hyperimts uv run python scripts/run_model.py --model hyperimts "$@"
