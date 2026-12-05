#!/usr/bin/env bash
# Results report: reports/report.md and reports/figures/ (~10 min). Run after 01-07; can also be run at any time on the runs finished so far.
# Rerun the same command after a crash: finished runs are skipped. Output: logs/08_report_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
logged 08_report uv run python scripts/report.py "$@"
