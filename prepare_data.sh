#!/usr/bin/env bash
# Data pipeline: raw sources in data/raw/ -> cleaned series (data/interim/) -> walk-forward folds, targets,
# ramp labels, day classes and sample indices (data/processed/). Run once, before 00_smoke_test.sh.
# Needs the raw files described in data/README.md. Output: logs/prepare_data_<date-time>.log.
source "$(dirname "$(readlink -f "$0")")/scripts/common.sh"
prepare() {
    set -e
    uv run python scripts/data/freeze_raw.py --verify   # raw files match configs/raw_manifest.yaml
    uv run python scripts/data/check_sources.py         # rows, period, step and variables of every source
    uv run python scripts/data/clean.py                 # data/interim/: clean series, exclusions; data audit
    uv run python scripts/data/make_split.py            # configs/split.yaml: walk-forward folds
    uv run python scripts/data/targets.py               # per fold: clear-sky model, k*, normalisation; ramps, days
    uv run python scripts/data/samples.py               # per fold: sample index
}
logged prepare_data prepare
