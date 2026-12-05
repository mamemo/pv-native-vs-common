#!/usr/bin/env bash
# Efficiency profile of every model x regime (fold 1; ~10 min). Run after 01-06.
# Rerun the same command after a crash: finished runs are skipped. Output: logs/07_efficiency_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 07_efficiency uv run python scripts/efficiency.py "$@"
