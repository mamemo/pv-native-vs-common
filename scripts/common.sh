# Sourced by the entry-point scripts: go to the repository root and run one command with its output shown and
# saved to logs/<script>_<date-time>.log (a new log per call, so a crash log is never overwritten).
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONUNBUFFERED=1
mkdir -p logs

logged() {   # logged <name> <command...>
    local name=$1; shift
    local log="logs/${name}_$(date +%Y%m%d-%H%M%S).log"
    echo "Log: $log"
    {
        echo "== $name started $(date) on $(hostname)"
        nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(no GPU info)"
        echo "== command: $*"
    } | tee "$log"
    "$@" 2>&1 | tee -a "$log"
    local status=${PIPESTATUS[0]}
    echo "== $name finished $(date) with exit status $status" | tee -a "$log"
    return "$status"
}
