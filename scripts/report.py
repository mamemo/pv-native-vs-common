"""Results report: every model in every regime, on the validation blocks of the three folds (or, with
--split test, on the test blocks: reports/report_test.md from results/test/, written by scripts/test_eval.py).

    uv run python scripts/report.py [--split test] [--smoke-root results/_smoke/<stamp>] [--no-plots]

Uses the latest finished run of each model x regime x fold (results/runs/). Writes reports/report.md and
reports/figures/*.png:
  1. scores at the focus horizons (RMSE, MAE, nRMSE, bias, wMAPE, MARRE, R², CRPS, pinball, coverage),
     pooled over folds (mean ± std), on all samples and on ramp samples (P99 5- and 15-min windows);
     per-fold RMSE and CRPS in the appendix;
  2. skill against smart persistence (RMSE) with the folds in which its sign agrees;
  3. the effect of the input regime for each model (i vs ii, iii vs ii, iii vs i), per fold;
  4. native-rate models against the best baseline in the same regime;
  5. scores by sky condition (low / medium / high variability days);
  6. calibration of the 10-90 % band;
  7. efficiency profile (results/efficiency/efficiency.csv) and training cost;
  8. forecasts against the measured power on five validation days per sky class and fold.
A difference is called consistent when it has the same sign in all three folds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from pvcompare import REPO_ROOT, STUDY_ROOT  # noqa: E402
from pvcompare.selection import selected_runs  # noqa: E402
from pvcompare.sky import CLASSES, day_classes  # noqa: E402
from src.data.splits import fold_names  # noqa: E402
from src.eval.metrics import load_forecasts  # noqa: E402
from src.utils.repro import git_info  # noqa: E402

PROJECT = yaml.safe_load((REPO_ROOT / "configs" / "project.yaml").read_text())
H = PROJECT["focus_horizons_min"]
COLS = [f"{h} min" for h in H] + ["all"]
KEYS = [str(h) for h in H] + ["all"]
MODELS = ["smart_persistence", "itransformer", "tsmixer", "crossformer", "hyperimts", "reimts"]
BASELINES = ["itransformer", "tsmixer", "crossformer"]
NATIVE = ["hyperimts", "reimts"]
LABEL = {"smart_persistence": "Smart persistence", "itransformer": "iTransformer", "tsmixer": "TSMixer",
         "crossformer": "Crossformer", "hyperimts": "HyperIMTS", "reimts": "ReIMTS"}
# categorical slots 1-6 in fixed order (one per model); the regime is the line style
COLOR = {"smart_persistence": "#2a78d6", "itransformer": "#eb6834", "tsmixer": "#1baf7a",
         "crossformer": "#eda100", "hyperimts": "#e87ba4", "reimts": "#008300"}
STYLE = {"coarse60": ":", "ffill_1min": "--", "native": "-", "all": "-"}
REGIMES = ["coarse60", "ffill_1min", "native"]
RLABEL = {**yaml.safe_load((STUDY_ROOT / "configs" / "regime_labels.yaml").read_text())["labels"], "all": "—"}
SHORT = {"coarse60": "(i)", "ffill_1min": "(ii)", "native": "(iii)", "all": ""}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
METRICS = [
    ("rmse_mw", "RMSE (MW)", 1),
    ("mae_mw", "MAE (MW)", 1),
    ("nrmse_pct", "nRMSE (% of 1640 MW capacity)", 2),
    ("bias_mw", "Bias (MW, forecast − measured)", 1),
    ("wmape_pct", "wMAPE (%, Σ|error| / Σ|measured|)", 2),
    ("marre_pct", "MARRE (%, MAE / range of measured power in the scored set)", 2),
    ("r2", "R²", 3),
    ("crps_mw", "CRPS (MW, approximation: 2 × mean pinball over 3 quantiles)", 1),
    ("pinball_mw", "Pinball loss (MW, mean over the 3 quantiles)", 1),
    ("coverage_pct", "Coverage of the 10–90 % band (%, target 80)", 1),
]
SUBSETS = [("all", "All validation samples"), ("ramp_P99_w5", "Ramp samples, P99 5-min window"),
           ("ramp_P99_w15", "Ramp samples, P99 15-min window")]


def name(m: str, r: str) -> str:
    return LABEL[m] if m == "smart_persistence" else f"{LABEL[m]} {SHORT[r]}"


BLOCK = {"val": "validation", "test": "test"}
PREFIX = {"val": "", "test": "test_"}      # figure file names


def test_runs(root: Path, folds: list[str]) -> dict:
    """(model, regime, fold) -> results/test/ directory holding the test scores of the run that stands for it."""
    out = {}
    for f in folds:
        sp = sorted(d for d in (root / "test" / "smart_persistence" / "all").glob(f"*_{f}_s0")
                    if (d / "scores_test.csv").exists())
        if sp:
            out[("smart_persistence", "all", f)] = sp[-1]
    for (m, r, f), src in selected_runs(root, [m for m in MODELS if m != "smart_persistence"], folds).items():
        d = root / "test" / m / r / src.name
        if (d / "scores_test.csv").exists():
            out[(m, r, f)] = d
    return out


def latest_runs(root: Path, smoke: bool = False) -> dict:
    """(model, regime, fold) -> latest finished run directory."""
    return selected_runs(root, MODELS, fold_names(), smoke)


def md_table(df: pd.DataFrame, fmt="{:.1f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + " --- |" * (len(cols) + 1)]
    for i, r in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                 ("" if isinstance(v, float) and np.isnan(v) else str(v)) for v in r]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def values(scores: dict, key: tuple, subset: str, metric: str, sky: str | None = None) -> list[float] | None:
    s = scores.get(key)
    if s is None:
        return None
    if sky is not None:
        if "sky" not in s.columns:
            return None
        s = s[s.sky == sky]
    s = s[s.subset == subset].set_index("horizon")
    if metric not in s.columns or s.empty:
        return None
    return [float(s[metric].get(k, np.nan)) for k in KEYS]


def per_fold(scores, m, r, subset, metric, folds, sky=None) -> np.ndarray | None:
    v = [values(scores, (m, r, f), subset, metric, sky) for f in folds]
    if any(x is None for x in v):
        return None
    return np.array(v, float)


def combos(runs: dict) -> list[tuple[str, str]]:
    have = {(m, r) for m, r, _ in runs}
    out = [(m, r) for m in MODELS for r in ["all", *REGIMES] if (m, r) in have]
    return out


def pooled_table(scores, runs, subset, metric, digits, folds, sky=None) -> pd.DataFrame:
    rows = {}
    for m, r in combos(runs):
        a = per_fold(scores, m, r, subset, metric, folds, sky)
        if a is None:
            done = [f for f in folds if values(scores, (m, r, f), subset, metric, sky) is not None]
            if done:
                rows[name(m, r) + f" ({len(done)} fold{'s' if len(done) > 1 else ''})"] = [
                    np.nanmean([values(scores, (m, r, f), subset, metric, sky)[i] for f in done])
                    for i in range(len(KEYS))]
            continue
        rows[name(m, r)] = [f"{mu:.{digits}f} ± {sd:.{digits}f}" for mu, sd in zip(a.mean(0), a.std(0))]
    df = pd.DataFrame.from_dict(rows, orient="index", columns=COLS)
    df.index.name = "model (regime)"
    return df


def fold_table(scores, runs, subset, metric, folds) -> pd.DataFrame:
    rows = {}
    for m, r in combos(runs):
        for f in folds:
            v = values(scores, (m, r, f), subset, metric)
            if v is not None:
                rows[f"{name(m, r)} — {f}"] = v
    df = pd.DataFrame.from_dict(rows, orient="index", columns=COLS)
    df.index.name = "model (regime) — fold"
    return df


def diff_table(scores, pairs, subset, folds, metric="rmse_mw", relative=True, sky=None):
    """pairs: [(label, (m_a, r_a), (m_b, r_b))] -> rows: pooled 100 x (1 - a / b) (or a - b), with the
    horizons at which all folds agree in sign marked."""
    rows, notes = {}, {}
    for label, A, B in pairs:
        a = per_fold(scores, *A, subset, metric, folds, sky)
        b = per_fold(scores, *B, subset, metric, folds, sky)
        if a is None or b is None:
            continue
        d = 100 * (1 - a / b) if relative else a - b
        cons = (d > 0).all(0) | (d < 0).all(0)
        rows[label] = [f"{mu:+.1f} ± {sd:.1f}{' ✓' if c else ''}" for mu, sd, c in zip(d.mean(0), d.std(0), cons)]
    df = pd.DataFrame.from_dict(rows, orient="index", columns=COLS)
    df.index.name = "comparison"
    return df


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_by_horizon(scores, runs, folds, subset, metric, ylabel, out: Path, skill=False):
    """One panel per regime; each model a line (pooled mean over folds) against the forecast horizon."""
    regs = [r for r in REGIMES if any(rr == r for _, rr in combos(runs))]
    if not regs:
        return None
    fig, axes = plt.subplots(1, len(regs), figsize=(4.6 * len(regs), 3.4), sharey=True, squeeze=False)
    sp = per_fold(scores, "smart_persistence", "all", subset, "rmse_mw", folds)
    for ax, r in zip(axes[0], regs):
        for m, rr in combos(runs):
            if rr not in (r, "all"):
                continue
            a = per_fold(scores, m, rr, subset, metric, folds)
            if a is None:
                continue
            if skill:
                if sp is None or m == "smart_persistence":
                    continue
                a = 100 * (1 - a / sp)
            ax.plot(H, a.mean(0)[:-1], STYLE[rr], color=COLOR[m], lw=2, marker="o", ms=4, label=LABEL[m])
        ax.set_title(RLABEL[r], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("horizon (min)", fontsize=8, color=MUTED)
        if skill:
            ax.axhline(0, color=MUTED, lw=0.8)
        _style(ax)
    axes[0, 0].set_ylabel(ylabel, fontsize=8, color=MUTED)
    labels = []
    for ax in axes[0]:
        labels += [l for l in ax.get_legend_handles_labels()[1] if l not in labels]
    inv = {v: k for k, v in LABEL.items()}
    handles = [matplotlib.lines.Line2D([], [], color=COLOR[inv[l]], lw=2, marker="o", ms=4) for l in labels]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out.name


def fig_sky(scores, runs, folds, metric, xlabel, out: Path):
    """One panel per sky class: pooled score over all horizons of every model x regime (dot = mean,
    bar = range over folds)."""
    cs = combos(runs)
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(4.2 * len(CLASSES), 0.32 * len(cs) + 1.2), sharey=True)
    for ax, c in zip(axes, CLASSES):
        for i, (m, r) in enumerate(cs):
            a = per_fold(scores, m, r, "all", metric, folds, sky=c)
            if a is None:
                continue
            v = a[:, -1]
            ax.plot([v.min(), v.max()], [i, i], color=COLOR[m], lw=2, alpha=0.5)
            ax.plot(v.mean(), i, "o", color=COLOR[m], ms=8, mec="white", mew=2)
        ax.set_yticks(range(len(cs)), [name(m, r) for m, r in cs], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(c, fontsize=9, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out.name


def fig_calibration(scores, runs, folds, out: Path):
    """Share of measured values below each forecast quantile (all horizons, pooled) against its target."""
    cs = combos(runs)
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(cs) + 1.3))
    for i, (m, r) in enumerate(cs):
        for qcol, target in (("below_q10_pct", 10), ("below_q50_pct", 50), ("below_q90_pct", 90)):
            a = per_fold(scores, m, r, "all", qcol, folds)
            if a is not None:
                ax.plot(a[:, -1].mean(), i, "o", color=COLOR[m], ms=8, mec="white", mew=2)
    for t in (10, 50, 90):
        ax.axvline(t, color=MUTED, lw=0.8, ls="--")
    ax.set_yticks(range(len(cs)), [name(m, r) for m, r in cs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("% of measured values below q10 / q50 / q90 (dashed: targets 10, 50, 90)", fontsize=8, color=MUTED)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out.name


def plot_days(fold, runs, store, index, out_dir: Path, horizons=(15, 60), suffix="", split="val") -> list[str]:
    """Median forecasts at `horizons` against measured power, five validation days per sky class. Lines:
    smart persistence, each baseline in regime (ii), each native-rate model in regime (iii)."""
    shown = [("smart_persistence", "all")] + [(m, "ffill_1min") for m in BASELINES] + [(m, "native") for m in NATIVE]
    fc = {(m, r): load_forecasts(runs[(m, r, fold)] / f"forecasts_{split}.npz") for m, r in shown if (m, r, fold) in runs}
    if not fc:
        return []
    val = index[index.block == split]
    pos_all = np.searchsorted(store.target_t, val.t0.to_numpy())
    dates = pd.to_datetime(val.date).dt.date
    cls = dates.map(day_classes()).fillna("")
    daily = pd.DataFrame({"date": dates, "cls": cls}).groupby("date").agg(cls=("cls", "first"), n=("cls", "size"))
    files = []
    for c in CLASSES:
        days = daily[(daily.cls == c) & (daily.n >= 300)].index.tolist()
        if not days:
            continue
        pick = [days[i] for i in np.unique(np.linspace(0, len(days) - 1, min(5, len(days))).round().astype(int))]
        fig, axes = plt.subplots(len(pick), len(horizons), figsize=(5.5 * len(horizons), 2.1 * len(pick) + 0.6),
                                 sharey=True, squeeze=False)
        for row, day in enumerate(pick):
            sel = (dates == day).to_numpy()
            t0 = val.t0.to_numpy()[sel]
            for col, h in enumerate(horizons):
                ax = axes[row, col]
                tgt = pos_all[sel] + h
                xs = pd.to_datetime(store.target_t[tgt] * 60_000_000_000, utc=True).tz_convert("Asia/Dubai").tz_localize(None)
                ax.plot(xs, store.power[tgt], color=INK, lw=2, label="Measured")
                for (m, r), (ft0, q) in fc.items():
                    k = np.searchsorted(ft0, t0)
                    ok = (k < len(ft0)) & (ft0[np.clip(k, 0, len(ft0) - 1)] == t0)
                    ax.plot(xs[ok], q[k[ok], h - 1, 1] * store.p_clear[tgt[ok]], STYLE[r], color=COLOR[m], lw=1.2,
                            label=name(m, r))
                ax.set_title(f"{day} — {h} min ahead", fontsize=9, color=INK, loc="left")
                _style(ax)
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
                if col == 0:
                    ax.set_ylabel("MW", fontsize=8, color=MUTED)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fh = fig.get_figheight()
        fig.suptitle(f"{fold} {BLOCK[split]}, {c} days (forecast plotted at its target time)", fontsize=10, color=INK,
                     y=1.0 - 0.08 / fh, va="top")
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 1.0 - 0.32 / fh))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fh))
        fname = f"{PREFIX[split]}days_{fold}_{c.replace(' ', '_')}{suffix}.png"
        fig.savefig(out_dir / fname, dpi=110)
        plt.close(fig)
        files.append(fname)
    return files


# --------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-root", type=Path, help="report on a smoke run (written inside that folder)")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="test: the test blocks (results/test/, scripts/test_eval.py) -> reports/report_test.md")
    a = p.parse_args()
    split, bn, pre = a.split, BLOCK[a.split], PREFIX[a.split]
    root = a.smoke_root or STUDY_ROOT / "results"
    out = (a.smoke_root / "report.md") if a.smoke_root else \
        STUDY_ROOT / "reports" / ("report.md" if split == "val" else "report_test.md")
    fig_dir = out.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    folds = fold_names()

    runs = latest_runs(root, smoke=bool(a.smoke_root)) if split == "val" else test_runs(root, folds)
    subsets = [(k, t.replace("validation", bn)) for k, t in SUBSETS]
    if a.smoke_root:                      # smoke runs cover fold 1 only
        folds = sorted({f for *_, f in runs}) or folds
    scores, sky = {}, {}
    for k, d in runs.items():
        scores[k] = pd.read_csv(d / f"scores_{split}.csv", dtype={"horizon": str})
        if (d / f"scores_{split}_sky.csv").exists():
            sky[k] = pd.read_csv(d / f"scores_{split}_sky.csv", dtype={"horizon": str})
    summ = {k: json.loads((d / "summary.json").read_text()) for k, d in runs.items()}
    git = git_info()

    L = [f"# Results — native-rate and common-grid forecasting of PV power, {bn} blocks", "",
         f"Generated by `scripts/report.py` on {dt.date.today()} (commit `{git['commit'][:7]}`"
         f"{', uncommitted changes' if git['dirty'] else ''}). "
         + ("Validation blocks of the walk-forward folds only." if split == "val" else
            "Test blocks of the walk-forward folds (Aug–Dec 2024, Jan–May 2025, Jun–Oct 2025): each fold's "
            "final model, with the settings and checkpoint chosen on validation, scored once on the 5 months after "
            "its validation block (`scripts/test_eval.py`). Nothing was retrained or reselected."), "",
         "Regimes: " + "; ".join(f"{RLABEL[r]} = `{r}`" for r in REGIMES) + ". Scores in MW against measured power, "
         "on target minutes with the sun above 10°. Pooled = mean ± std over the folds. ✓ = same sign in every fold.",
         ""]
    L += ["## Runs", ""]
    expected = [("smart_persistence", "all")] + [(m, r) for m in BASELINES for r in REGIMES[:2]] + \
               [(m, r) for m in NATIVE for r in REGIMES]
    missing = [f"{name(m, r)} {f}" for m, r in expected for f in folds if (m, r, f) not in runs]
    L.append(f"{len(runs)} finished runs." + (f" **Missing:** {', '.join(missing)}." if missing else " None missing."))

    # 1. scores
    for subset, title in subsets:
        L += ["", f"## {title}"]
        for col, label, digits in METRICS:
            L += ["", f"### {label}", "", md_table(pooled_table(scores, runs, subset, col, digits, folds),
                                                      fmt=f"{{:.{digits}f}}")]

    # 2. skill
    L += ["", "## Skill against smart persistence (%, 1 − RMSE / RMSE of smart persistence)", ""]
    for subset, title in subsets:
        pairs = [(name(m, r), (m, r), ("smart_persistence", "all")) for m, r in combos(runs) if m != "smart_persistence"]
        L += [f"### {title}", "", md_table(diff_table(scores, pairs, subset, folds)), ""]

    # 3. regimes
    L += ["## Effect of the input regime (%, RMSE reduction of the first regime against the second)", "",
          "Positive = the first regime gives lower RMSE.", ""]
    pairs = []
    for m in BASELINES + NATIVE:
        pairs.append((f"{LABEL[m]}: (ii) vs (i)", (m, "ffill_1min"), (m, "coarse60")))
        if m in NATIVE:
            pairs += [(f"{LABEL[m]}: (iii) vs (ii)", (m, "native"), (m, "ffill_1min")),
                      (f"{LABEL[m]}: (iii) vs (i)", (m, "native"), (m, "coarse60"))]
    for subset, title in subsets:
        L += [f"### {title}", "", md_table(diff_table(scores, pairs, subset, folds)), ""]

    # 4. native-rate models vs baselines
    L += ["## Native-rate models against the baselines (%, RMSE reduction of the native-rate model)", "",
          "Within each regime, against each baseline; and each native-rate model in regime (iii) against every "
          "baseline in its own better regime (lower pooled RMSE over all horizons).", ""]
    pairs = []
    for r in REGIMES[:2]:
        pairs += [(f"{LABEL[n]} vs {LABEL[b]}, both {SHORT[r]}", (n, r), (b, r)) for n in NATIVE for b in BASELINES]
    for b in BASELINES:
        best = []
        for r in REGIMES[:2]:
            v = per_fold(scores, b, r, "all", "rmse_mw", folds)
            if v is not None:
                best.append((v[:, -1].mean(), r))
        if best:
            rb = min(best)[1]
            pairs += [(f"{LABEL[n]} (iii) vs {LABEL[b]} {SHORT[rb]}", (n, "native"), (b, rb)) for n in NATIVE]
    for subset, title in subsets:
        L += [f"### {title}", "", md_table(diff_table(scores, pairs, subset, folds)), ""]

    # 5. sky classes
    L += ["## By sky condition", "",
          "Days are classed by the variability of k* (std of its 1-min changes over daylight): low ≤ 0.0067 < "
          "medium ≤ 0.0261 < high (thresholds from the training days of fold 1; `configs/sky_classes.yaml`). "
          "A forecast belongs to the day of its issue time.", ""]
    from src.data.store import Store  # noqa: E402
    counts = {}
    for f in folds:
        idx = pd.read_parquet(REPO_ROOT / "data" / "processed" / f / "samples.parquet")
        v = idx[idx.block == split]
        dates = pd.to_datetime(v.date).dt.date.drop_duplicates()
        counts[f] = dates.map(day_classes()).fillna("no class").value_counts()
    cdf = pd.DataFrame(counts).fillna(0).astype(int)
    cdf.index.name = f"{bn} days"
    L += [md_table(cdf, fmt="{}"), ""]
    for c in CLASSES:
        L += [f"### {c.capitalize()} days", ""]
        for col, label, digits in [("rmse_mw", "RMSE (MW)", 1), ("crps_mw", "CRPS (MW)", 1),
                                   ("coverage_pct", "Coverage of the 10–90 % band (%)", 1)]:
            L += [f"{label}:", "", md_table(pooled_table(sky, runs, "all", col, digits, folds, sky=c),
                                            fmt=f"{{:.{digits}f}}"), ""]
        pairs = [(name(m, r), (m, r), ("smart_persistence", "all")) for m, r in combos(runs) if m != "smart_persistence"]
        L += ["Skill against smart persistence (%, RMSE):", "", md_table(diff_table(sky, pairs, "all", folds, sky=c)), ""]
        for subset in ("ramp_P99_w5", "ramp_P99_w15"):
            L += [f"RMSE (MW), ramp samples ({subset}):", "",
                  md_table(pooled_table(sky, runs, subset, "rmse_mw", 1, folds, sky=c)), ""]

    # 6. calibration
    L += ["## Calibration of the quantiles (all samples)", ""]
    for col, label in [("below_q10_pct", "% of measured values below q10 (target 10)"),
                       ("below_q50_pct", "% below q50 (target 50)"), ("below_q90_pct", "% below q90 (target 90)")]:
        L += [f"{label}:", "", md_table(pooled_table(scores, runs, "all", col, 1, folds)), ""]

    # 7. efficiency and cost (validation report); test report: how the test scores were obtained
    if split == "test":
        L += ["## Test evaluation", "",
              "Each run's best checkpoint first re-predicted its validation block; the forecasts had to match the "
              "saved ones (max |difference| in k* below) before the test block was read. Smart persistence was "
              "rerun with the same validation choice. Efficiency, training cost and settings: `reports/report.md`.", ""]
        rows = {}
        for (m, r, f), d in sorted(runs.items(), key=lambda kv: (MODELS.index(kv[0][0]), kv[0][1], kv[0][2])):
            s_ = json.loads((d / "summary.json").read_text())
            rows[f"{name(m, r)} — {f}"] = {
                "source run": f"`{s_.get('source_run') or d.name}`",
                "best epoch": s_.get("best_epoch", "—"),
                "val check: max diff (k*)": (f"{s_['val_max_abs_diff_kstar']:.1e}" if "val_max_abs_diff_kstar" in s_
                                             else "rerun, same val RMSE"),
                "test RMSE (MW)": round(s_.get("test_rmse_mw_all", float("nan")), 1)}
        if rows:
            df = pd.DataFrame.from_dict(rows, orient="index")
            df.index.name = "run"
            L += [md_table(df, fmt="{}"), ""]
    eff = root / "efficiency" / "efficiency.csv"
    if split == "val":
        L += ["## Efficiency", ""]
    if split == "test":
        pass
    elif eff.exists():
        e = pd.read_csv(eff)
        e.insert(0, "setting", [name(m, r) for m, r in zip(e.model, e.regime)])
        e = e.drop(columns=["model", "regime"]).set_index("setting")
        L += [md_table(e, fmt="{}"), "",
              "FLOPs count matrix products and convolutions only. Latency: one window; throughput: at the "
              "evaluation batch size; training step: one optimizer step at the training batch size "
              "(ReIMTS: 2 × 16 samples). Hours and epochs from the final runs.", ""]
    else:
        L += ["`results/efficiency/efficiency.csv` not found (run the efficiency script).", ""]
    rows = {}
    for (m, r, f), s in sorted(summ.items() if split == "val" else [], key=lambda kv: (MODELS.index(kv[0][0]), kv[0][1], kv[0][2])):
        if m == "smart_persistence":
            continue
        rows[f"{name(m, r)} — {f}"] = {"best epoch": s.get("best_epoch"), "epochs run": s.get("epochs_run"),
                                       "stop": s.get("stop_reason"), "train hours": round(s["seconds"] / 3600, 2),
                                       "s / epoch": s.get("seconds_per_epoch"), "parameters": s.get("n_params"),
                                       "peak GPU MB": s.get("peak_gpu_mem_mb"),
                                       "val pinball (k*)": round(s["best_val_loss"], 5)}
    if rows:
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.name = "run"
        L += ["### Training cost of the final runs", "", md_table(df, fmt="{}"), ""]
    if split == "val":
        L += ["### Settings", ""]
    tuned_dir = (root / "tuned") if a.smoke_root else STUDY_ROOT / "configs" / "tuned"
    for m in (BASELINES if split == "val" else []):
        for r in REGIMES[:2]:
            t = tuned_dir / f"{m}_{r}.yaml"
            tr = root / "tuning" / m / r / "trials.csv"
            if t.exists():
                L.append(f"- {name(m, r)}: `{yaml.safe_load(t.read_text())['model']}`")
            if tr.exists():
                d = pd.read_csv(tr)
                ok = d[np.isfinite(d.val_loss.astype(float))]
                if len(ok):
                    L.append(f"  - {len(ok)} of {len(d)} tuning trials finished; validation loss best "
                             f"{ok.val_loss.min():.5f}, median {ok.val_loss.median():.5f}, worst {ok.val_loss.max():.5f}")
    for m in (NATIVE if split == "val" else []):   # settings as recorded in each run (fold 1)
        for r in REGIMES:
            if (m, r, folds[0]) not in runs:
                continue
            c = yaml.safe_load((runs[(m, r, folds[0])] / "config.yaml").read_text())
            m_cfg = {k: v for k, v in c["model"].items() if k != "name"}
            t = c["train"]
            L.append(f"- {name(m, r)}: `{m_cfg}`; batch {t['batch_size']}"
                     f"{' × ' + str(t['grad_accum_steps']) + ' accumulated' if t.get('grad_accum_steps', 1) > 1 else ''}"
                     f", at most {t['max_epochs']} epochs, patience {t['patience']}")

    # appendix: per fold
    L += ["", "## Appendix: per-fold scores", ""]
    for subset, title in subsets:
        for col, label in [("rmse_mw", "RMSE (MW)"), ("crps_mw", "CRPS (MW)")]:
            L += [f"### {title}: {label}", "", md_table(fold_table(scores, runs, subset, col, folds)), ""]

    # 8. figures
    if not a.no_plots and runs:
        figs = []
        for subset, title in subsets:
            n1 = fig_by_horizon(scores, runs, folds, subset, "rmse_mw", "RMSE (MW)", fig_dir / (pre + f"rmse_{subset}.png"))
            n2 = fig_by_horizon(scores, runs, folds, subset, "rmse_mw", "skill vs smart persistence (%)",
                                fig_dir / (pre + f"skill_{subset}.png"), skill=True)
            figs += [(f"{title}: RMSE by horizon (pooled)", n1), (f"{title}: skill against smart persistence", n2)]
        figs.append(("RMSE over all horizons by sky class (dot: mean over folds; bar: range)",
                     fig_sky(sky, runs, folds, "rmse_mw", "RMSE (MW), all horizons", fig_dir / (pre + "sky_rmse.png"))))
        figs.append(("CRPS over all horizons by sky class",
                     fig_sky(sky, runs, folds, "crps_mw", "CRPS (MW), all horizons", fig_dir / (pre + "sky_crps.png"))))
        figs.append(("Calibration", fig_calibration(scores, runs, folds, fig_dir / (pre + "calibration.png"))))
        L += ["## Figures", "", "Line style: dotted = regime (i), dashed = (ii), solid = (iii) and smart persistence.", ""]
        for title, n in figs:
            if n:
                L += [f"### {title}", "", f"![{n}](figures/{n})", ""]
        L += ["## Forecasts against the measured power", "",
              f"Median forecasts plotted at their target time for five {bn} days per sky class (evenly spaced "
              "through the block): smart persistence, the baselines in regime (ii), the native-rate models in regime "
              "(iii). First at 15 and 60 min ahead, then at 1, 5 and 10 min.", ""]
        for f in folds:
            if not any(k[2] == f for k in runs):
                continue
            store = Store(f)
            index = pd.read_parquet(REPO_ROOT / "data" / "processed" / f / "samples.parquet")
            for n in plot_days(f, runs, store, index, fig_dir, split=split) + \
                    plot_days(f, runs, store, index, fig_dir, (1, 5, 10), "_short", split=split):
                L.append(f"![{n}](figures/{n})")
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
