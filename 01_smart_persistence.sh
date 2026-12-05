#!/usr/bin/env bash
# Smart persistence on folds 1-3 (CPU, ~1 min per fold). Same for every regime (reads power history only).
# Rerun the same command after a crash: finished runs are skipped. Output: logs/01_smart_persistence_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 01_smart_persistence uv run python scripts/smart_persistence.py "$@"
