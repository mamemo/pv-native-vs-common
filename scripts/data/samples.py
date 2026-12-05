"""Sample construction pipeline: sample index per walk-forward fold, plus counts and loader checks.

    uv run python scripts/data/samples.py

Writes:
    data/processed/<fold>/samples.parquet   t0, issue_time, date, block, n_valid_horizons,
                                            stride_phase, sky_class, highly_variable,
                                            ramp_<ground truth> (target window holds a ramp)
    reports/data/samples_report.md                counts per fold, block, sky class and ramp setting;
                                            observations per sample and load time per regime
"""

from __future__ import annotations

import datetime as dt
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data import splits  # noqa: E402
from src.data.datasets import GridDataset, NativeDataset, lag_features  # noqa: E402
from src.data.samples import build_index, ramp_in_window  # noqa: E402
from src.data.store import Store, regime_configs  # noqa: E402
from src.utils.repro import git_info  # noqa: E402

warnings.filterwarnings("ignore")
P = ROOT / "data" / "processed"
PROJECT = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text())
RAMP_GTS = ["P99_w5", "P99_w15", "P99_w60", "P99.9_w5", "rate10_w5"]
PROFILE_REGIMES = ["native", "ffill_1min", "coarse60", "power_only", "e10_1min_to_5"]


def md(df: pd.DataFrame) -> str:
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = list(map(str, df.columns))
    return "\n".join(["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
                     + ["| " + " | ".join(str(x) for x in row) + " |" for row in df.itertuples(index=False)])


def main() -> None:
    sky = pd.read_csv(P / "sky_class.csv", parse_dates=["date"])
    sky["date"] = sky.date.dt.date
    labels = pd.read_parquet(P / "ramp_labels.parquet")

    count_rows, sky_rows, ramp_rows, prof_rows = [], [], [], []
    for fold in splits.fold_names():
        print(f"{fold}: building store and sample index ...")
        store = Store(fold)
        index, counts = build_index(store, splits.fold_days(fold), PROJECT, sky)
        for gt in RAMP_GTS:
            index[f"ramp_{gt}"] = ramp_in_window(index, labels, gt, PROJECT["horizon_min"])
        index.to_parquet(P / fold / "samples.parquet", index=False)

        for b, c in counts.items():
            per_epoch = c["kept"] // PROJECT["train_issue_stride_min"] if b == "train" else c["kept"]
            count_rows.append({"fold": fold, "block": b, **c,
                               "excluded share": f"{c['excluded'] / max(c['daylight_issue_times'], 1):.1%}",
                               "used per epoch (approx.)": per_epoch})
        for b in ("train", "val", "test"):
            sub = index[index.block == b]
            vc = sub.groupby("date").sky_class.first().value_counts()
            sky_rows.append({"fold": fold, "block": b, **{c: int(vc.get(c, 0)) for c in
                                                         ["clear", "variable", "overcast", "insufficient_data"]},
                             "highly variable days": int(sub.groupby("date").highly_variable.first().sum())})
            ramp_rows.append({"fold": fold, "block": b, "samples": len(sub),
                              **{f"with {gt} ramp": f"{int(sub[f'ramp_{gt}'].sum()):,} ({sub[f'ramp_{gt}'].mean():.1%})"
                                 for gt in RAMP_GTS}})

        if fold == splits.fold_names()[-1]:  # profile loaders on the largest fold
            print(f"{fold}: profiling loaders ...")
            rng = np.random.default_rng(0)
            for regime in PROFILE_REGIMES:
                view = store.view(regime)
                ds = NativeDataset(store, view, index, PROJECT, "train")
                pick = rng.choice(len(ds), size=300, replace=False)
                t = time.perf_counter()
                n_obs = [len(ds[int(i)]["obs_t"]) for i in pick]
                dt_native = (time.perf_counter() - t) / len(pick) * 1000
                gds = GridDataset(store, view, index, PROJECT, "train")
                t = time.perf_counter()
                for i in pick[:100]:
                    gds[int(i)]
                dt_grid = (time.perf_counter() - t) / 100 * 1000
                prof_rows.append({"regime": regime, "series": len(view.names),
                                  "obs per sample (native list)": f"{np.mean(n_obs):.0f} ({min(n_obs)}–{max(n_obs)})",
                                  "ms per sample (list)": f"{dt_native:.2f}", "ms per sample (grid)": f"{dt_grid:.2f}"})
            view = store.view("native")
            rates = {n: 1 for n in view.names}
            rates.update({n: 30 for n in regime_configs()["groups"]["irbt"]})
            rates.update({n: 60 for n in regime_configs()["groups"]["merra"]})
            t = time.perf_counter()
            lf = lag_features(view, index.t0.to_numpy(), rates, PROJECT["context_min"])
            lag_info = (f"{lf.shape[1]} features for {len(lf):,} samples in {time.perf_counter() - t:.1f} s; "
                        f"missing values: {int(lf.isna().sum().sum())}")

    g = git_info()
    av = PROJECT["availability"]
    text = f"""# Sample construction report — samples and loaders

Generated by `scripts/data/samples.py` on {dt.date.today()} (commit `{g['commit'][:7]}`{', uncommitted changes' if g['dirty'] else ''}).

## Sample definition

- **Issue times** t0: every minute with the sun above {PROJECT['solar_elevation_threshold_deg']}°, on the days of each fold's blocks.
- **Inputs:** observations with timestamp in (t0 − {PROJECT['context_min']} min, t0] that are **available** at t0:
  sensors immediately; MERRA-2 hourly averages from the end of their hour (T + 30 min); IRBT {av['irbt_latency_min']} min after its
  scan (**assumed** operational latency; `configs/project.yaml`). Power history enters as the fold's k*.
- **Targets:** k* at t0 + 1 … t0 + {PROJECT['horizon_min']} min; minutes with the sun below the threshold are masked.
- **Exclusions:** an issue time is skipped if any minute of [t0 − {PROJECT['context_min']} min, t0 + {PROJECT['horizon_min']} min] is excluded
  (curtailment, data gap, data artifact). Only those examples are skipped; the series stay complete.
- **Training subsample, rotating:** each epoch uses every {PROJECT['train_issue_stride_min']}th issue time of the training block, with the
  offset shifted by one minute per epoch, so every issue time (and every ramp at every horizon) is used over
  {PROJECT['train_issue_stride_min']} epochs at the cost of one subsample per epoch. Validation and test use every minute.
- Inputs are transformed and standardised with each fold's own training statistics (target construction).

## Issue times per fold and block

{md(pd.DataFrame(count_rows))}

## Days per sky class (days that have at least one sample)

{md(pd.DataFrame(sky_rows))}

## Samples whose 60-min target window contains a ramp

{md(pd.DataFrame(ramp_rows))}

## Input regimes (`configs/regimes.yaml`) — observations per sample and load time, {splits.fold_names()[-1]} training

{md(pd.DataFrame(prof_rows))}

LightGBM lag features ({splits.fold_names()[-1]}, all samples): {lag_info}.

Every regime keeps power history at 1 min. The 1-min grid (`GridDataset`) holds {PROJECT['context_min']} steps for every series; the
native list (`NativeDataset`) holds only real, available observations, so its size shows the cost difference between
regimes (E8).
"""
    (ROOT / "reports" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "data" / "samples_report.md").write_text(text)
    print("wrote data/processed/<fold>/samples.parquet and reports/data/samples_report.md")


if __name__ == "__main__":
    main()
