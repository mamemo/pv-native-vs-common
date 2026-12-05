#!/usr/bin/env bash
# Every step of 01-08 with tiny budgets (2 tuning trials x 1 epoch, 1 training epoch, 20 batches per epoch,
# fold 1 only), so a code or memory problem shows up in ~20 min instead of after hours. Outputs go to
# results/_smoke/<date-time>/ (its own report.md included) and do not affect the real runs.
# Output: logs/00_smoke_test_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
export PVC_SMOKE_ROOT="results/_smoke/$(date +%Y%m%d-%H%M%S)"
smoke() {
    local failed=()
    uv run python scripts/smart_persistence.py --smoke || failed+=(smart_persistence)
    for m in itransformer tsmixer crossformer hyperimts reimts; do
        uv run python scripts/run_model.py --model "$m" --smoke || failed+=("$m")
    done
    uv run python scripts/efficiency.py --smoke || failed+=(efficiency)
    uv run python scripts/report.py --smoke-root "$PVC_SMOKE_ROOT" || failed+=(report)
    if (( ${#failed[@]} )); then echo "SMOKE TEST FAILED: ${failed[*]} (see above)"; return 1; fi
    echo "SMOKE TEST PASSED. Report: $PVC_SMOKE_ROOT/report.md"
}
logged 00_smoke_test smoke
