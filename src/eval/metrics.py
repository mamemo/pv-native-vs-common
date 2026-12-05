"""Forecast scores, used on validation throughout model development.

Every model hands over the same thing: for each issue time t0, quantiles of k* [n, 60, 3]
(q10, q50, q90). Scores are in MW: forecast = k* quantile x clear-sky power at the target
minute; truth = measured power at that minute. Only unmasked target minutes (sun above the
threshold) count. Scores are computed at each focus horizon and over all 60 horizons
("all"), on all samples and on samples whose target window holds a ramp.

Columns
    n             scored (sample, horizon) pairs
    rmse_mw       of the median;  mae_mw;  bias_mw (forecast - truth);  nrmse_pct = rmse / capacity
    wmape_pct     sum |error| / sum |truth| (weighted MAPE; defined near zero power, unlike MAPE)
    marre_pct     mean |error| / (max - min of the measured power in the scored set)
                  (mean absolute range relative error)
    r2            1 - SSE / SST of the median against measured power, in the scored set
    (all point metrics use the median forecast q50)
    pinball_mw    mean pinball loss over the three quantiles, in MW
    crps_mw       2 x pinball_mw: an approximation of CRPS from 3 quantiles (stated as such)
    coverage_pct  share of truths inside [q10, q90] (target 80)
    below_q10/q50/q90_pct  share of truths below each quantile (targets 10, 50, 90)
    pinball_kstar mean pinball loss in k* units (the training / early-stopping loss)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.quantile import QUANTILES

RAMP_SUBSETS = ("ramp_P99_w5", "ramp_P99_w15")   # main-text ground truths


def target_arrays(store, t0: np.ndarray, horizon: int, thr: float) -> dict:
    """Truth arrays at t0 + 1 ... t0 + horizon for issue times t0: k*, MW, clear-sky MW, mask."""
    pos = np.searchsorted(store.target_t, t0)
    assert np.array_equal(store.target_t[pos], t0)
    j = pos[:, None] + np.arange(1, horizon + 1)[None, :]
    return {"y": store.kstar[j], "power": store.power[j], "p_clear": store.p_clear[j],
            "mask": store.elevation[j] > thr}


def _pinball(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    tau = np.asarray(QUANTILES)
    e = y[..., None] - q
    return np.maximum(tau * e, (tau - 1) * e).mean(-1)


def score(q: np.ndarray, truth: dict, capacity_mw: float, horizons: list[int]) -> pd.DataFrame:
    """q [n, H, 3] k* quantiles; truth from target_arrays. One row per horizon plus 'all'."""
    q = q.astype(np.float64)
    q_mw = q * truth["p_clear"][..., None]
    p = truth["power"].astype(np.float64)
    m = truth["mask"]
    err = q_mw[..., 1] - p
    pin_mw = _pinball(q_mw, p)
    pin_k = _pinball(q, truth["y"].astype(np.float64))
    inside = (p >= q_mw[..., 0]) & (p <= q_mw[..., 2])
    below = p[..., None] < q_mw

    rows = {}
    cols = [("h", h - 1) for h in horizons] + [("all", slice(None))]
    for name, sl in cols:
        mm = m[:, sl]
        n = int(mm.sum())
        if n == 0:
            continue
        e = err[:, sl][mm]
        y = p[:, sl][mm]
        mae = np.mean(np.abs(e))
        span = y.max() - y.min()
        sst = np.sum((y - y.mean()) ** 2)
        rows[name if name == "all" else int(sl + 1)] = {
            "n": n,
            "rmse_mw": float(np.sqrt(np.mean(e ** 2))),
            "mae_mw": float(mae),
            "bias_mw": float(np.mean(e)),
            "nrmse_pct": float(100 * np.sqrt(np.mean(e ** 2)) / capacity_mw),
            "wmape_pct": float(100 * np.sum(np.abs(e)) / np.sum(np.abs(y))) if np.sum(np.abs(y)) > 0 else np.nan,
            "marre_pct": float(100 * mae / span) if span > 0 else np.nan,
            "r2": float(1 - np.sum(e ** 2) / sst) if sst > 0 else np.nan,
            "pinball_mw": float(pin_mw[:, sl][mm].mean()),
            "crps_mw": float(2 * pin_mw[:, sl][mm].mean()),
            "coverage_pct": float(100 * inside[:, sl][mm].mean()),
            "below_q10_pct": float(100 * below[:, sl, 0][mm].mean()),
            "below_q50_pct": float(100 * below[:, sl, 1][mm].mean()),
            "below_q90_pct": float(100 * below[:, sl, 2][mm].mean()),
            "pinball_kstar": float(pin_k[:, sl][mm].mean()),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "horizon"
    return out


def evaluate(q: np.ndarray, t0: np.ndarray, store, index: pd.DataFrame, project: dict) -> pd.DataFrame:
    """Scores on all samples and on ramp samples (long table: subset, horizon, metrics)."""
    truth = target_arrays(store, t0, project["horizon_min"], project["solar_elevation_threshold_deg"])
    idx = index.set_index("t0").loc[t0]
    subsets = {"all": np.ones(len(t0), bool)}
    for s in RAMP_SUBSETS:
        subsets[s] = idx[s].to_numpy(bool)
    frames = []
    for name, sel in subsets.items():
        if sel.sum() == 0:
            continue
        df = score(q[sel], {k: v[sel] for k, v in truth.items()}, project["capacity_mw"],
                   project["focus_horizons_min"])
        df.insert(0, "subset", name)
        df.insert(1, "n_samples", int(sel.sum()))
        frames.append(df.reset_index())
    return pd.concat(frames, ignore_index=True)


def save_forecasts(path, t0: np.ndarray, q: np.ndarray) -> None:
    np.savez_compressed(path, t0=t0.astype(np.int64), q=q.astype(np.float32))


def load_forecasts(path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["t0"], d["q"]
