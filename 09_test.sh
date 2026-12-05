#!/usr/bin/env bash
# Final evaluation on the held-out test blocks (~1.5 h): every model x regime x fold of the report,
# from its saved best checkpoint; nothing is retrained or reselected. Each checkpoint
# first re-predicts its validation block and must match the saved forecasts. Then reports/report_test.md and
# reports/figures/test_*.png. Run after 01-08 and only once the compared settings are final.
# Rerun the same command after a crash: finished runs are skipped. Output: logs/09_test_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
final_test() {
    uv run python scripts/test_eval.py --final-test "$@"
    local status=$?
    uv run python scripts/report.py --split test || status=1
    return "$status"
}
logged 09_test final_test "$@"
