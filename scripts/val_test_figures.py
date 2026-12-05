"""Figures comparing the validation and test scores of the compared runs (technical report, section 9).

    uv run python scripts/val_test_figures.py

Reads the validation runs (results/runs/) and their test scores (results/test/, written by
09_test.sh) and writes:
    reports/figures/val_vs_test.png      RMSE and CRPS over all horizons, mean over folds: validation vs test
    reports/figures/test_skill_folds.png skill against smart persistence on each test block (consistency)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvcompare import STUDY_ROOT  # noqa: E402
from report import COLOR, GRID, INK, MODELS, MUTED, REGIMES, SHORT, LABEL, _style, latest_runs, test_runs  # noqa: E402
from src.data.splits import fold_names  # noqa: E402

RESULTS = STUDY_ROOT / "results"
FIG = STUDY_ROOT / "reports" / "figures"
FOLD_MARK = {"fold1": "o", "fold2": "s", "fold3": "^"}


def overall(path: Path, split: str) -> tuple[float, float]:
    s = pd.read_csv(path / f"scores_{split}.csv")
    r = s[(s.subset == "all") & (s.horizon.astype(str) == "all")].iloc[0]
    return float(r.rmse_mw), float(r.crps_mw)


def collect() -> pd.DataFrame:
    folds = fold_names()
    val, test = latest_runs(RESULTS), test_runs(RESULTS, folds)
    rows = []
    for key, d in test.items():
        m, r, f = key
        rows.append({"model": m, "regime": r, "fold": f, "split": "test", **dict(zip(("rmse", "crps"), overall(d, "test")))})
        rows.append({"model": m, "regime": r, "fold": f, "split": "val", **dict(zip(("rmse", "crps"), overall(val[key], "val")))})
    return pd.DataFrame(rows)


def label(m: str, r: str) -> str:
    return LABEL[m] if m == "smart_persistence" else f"{LABEL[m]} {SHORT[r]}"


def order(df: pd.DataFrame) -> list[tuple[str, str]]:
    keys = [(m, r) for m in MODELS for r in (["all"] if m == "smart_persistence" else REGIMES)
            if ((df.model == m) & (df.regime == r)).any()]
    t = df[df.split == "test"].groupby(["model", "regime"]).rmse.mean()
    return sorted(keys, key=lambda k: -t[k])          # best (lowest test RMSE) at the top


def fig_val_vs_test(df: pd.DataFrame) -> None:
    keys = order(df)
    mean = df.groupby(["model", "regime", "split"])[["rmse", "crps"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(keys) + 1.4), sharey=True)
    for ax, metric, title in zip(axes, ["rmse", "crps"], ["RMSE, all horizons (MW)", "CRPS, all horizons (MW)"]):
        _style(ax)
        for i, (m, r) in enumerate(keys):
            v, t = mean.loc[(m, r, "val"), metric], mean.loc[(m, r, "test"), metric]
            ax.plot([v, t], [i, i], color=COLOR[m], lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(v, i, "o", ms=8, mfc="white", mec=COLOR[m], mew=2, zorder=3)
            ax.plot(t, i, "o", ms=8, color=COLOR[m], mec="white", mew=2, zorder=3)
            ax.annotate(f"{t:.1f}", (t, i), xytext=(7, 0), textcoords="offset points", va="center",
                        fontsize=7, color=INK)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.margins(x=0.12)
    axes[0].set_yticks(range(len(keys)), [label(*k) for k in keys], fontsize=8, color=INK)
    handles = [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=MUTED, mew=2),
               matplotlib.lines.Line2D([], [], ls="", marker="o", ms=8, color=MUTED, mec="white", mew=2)]
    fig.legend(handles, ["validation blocks", "test blocks (value shown)"], loc="lower center", ncol=2,
               frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Validation vs test: mean over the three folds (sorted by test RMSE, best at the top)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIG / "val_vs_test.png", dpi=130)
    plt.close(fig)


def fig_skill_folds(df: pd.DataFrame) -> None:
    keys = [k for k in order(df) if k[0] != "smart_persistence"]
    t = df[df.split == "test"].set_index(["model", "regime", "fold"]).rmse
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(keys) + 1.4))
    _style(ax)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, (m, r) in enumerate(keys):
        sk = {f: 100 * (1 - t[(m, r, f)] / t[("smart_persistence", "all", f)]) for f in FOLD_MARK}
        ax.plot([min(sk.values()), max(sk.values())], [i, i], color=COLOR[m], lw=2, alpha=0.45)
        for f, v in sk.items():
            ax.plot(v, i, FOLD_MARK[f], ms=7, color=COLOR[m], mec="white", mew=1.5, zorder=3)
        ax.annotate(f"mean {np.mean(list(sk.values())):+.1f} %", (max(sk.values()), i), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(keys)), [label(*k) for k in keys], fontsize=8, color=INK)
    ax.set_xlabel("skill against smart persistence on the test block (%, RMSE over all horizons)", fontsize=8,
                  color=MUTED)
    ax.margins(x=0.15)
    handles = [matplotlib.lines.Line2D([], [], ls="", marker=mk, ms=7, color=MUTED) for mk in FOLD_MARK.values()]
    ax.legend(handles, ["fold 1 (Aug–Dec 2024)", "fold 2 (Jan–May 2025)", "fold 3 (Jun–Oct 2025)"],
              loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Test skill on each fold (sorted by test RMSE, best at the top)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "test_skill_folds.png", dpi=130)
    plt.close(fig)


def main() -> None:
    df = collect()
    fig_val_vs_test(df)
    fig_skill_folds(df)
    print(f"wrote {FIG / 'val_vs_test.png'} and {FIG / 'test_skill_folds.png'}")


if __name__ == "__main__":
    main()
