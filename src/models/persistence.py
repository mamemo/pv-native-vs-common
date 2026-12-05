"""Smart persistence: k* stays constant, the clear-sky curve moves.

Three estimates of the current k* from the minutes up to and including t0: the last value and
the means over the last 5 and 15 minutes. On each fold's validation block, the variant with the
lowest RMSE (MW) is kept separately for each horizon. Quantiles: the 10th and 90th percentiles of
that variant's k* errors on the fold's training block, per horizon, are added to the point
forecast (which is the median).
"""

from __future__ import annotations

import numpy as np

VARIANTS = {"last": 1, "mean5": 5, "mean15": 15}


def kstar_estimates(store, t0: np.ndarray) -> dict[str, np.ndarray]:
    """Current-k* estimates at each issue time (minutes t0 - w + 1 ... t0)."""
    pos = np.searchsorted(store.target_t, t0)
    assert np.array_equal(store.target_t[pos], t0)
    cs = np.concatenate([[0.0], np.cumsum(store.kstar, dtype=np.float64)])
    return {name: (cs[pos + 1] - cs[pos + 1 - w]) / w for name, w in VARIANTS.items()}


def rmse_mw_per_horizon(point_k: np.ndarray, truth: dict) -> np.ndarray:
    """point_k [n] (constant over horizons) -> RMSE in MW per horizon [H] on unmasked minutes."""
    f = point_k[:, None] * truth["p_clear"]
    e2 = np.where(truth["mask"], (f - truth["power"]) ** 2, 0.0)
    return np.sqrt(e2.sum(0) / np.maximum(truth["mask"].sum(0), 1))


def choose_variants(est_val: dict, truth_val: dict) -> tuple[list[str], dict]:
    """Per horizon, the variant with the lowest validation RMSE. Returns (choice per horizon, RMSE table)."""
    table = {name: rmse_mw_per_horizon(v, truth_val) for name, v in est_val.items()}
    names = list(table)
    best = np.argmin(np.stack([table[n] for n in names]), axis=0)
    return [names[i] for i in best], table


def point_forecast(est: dict, choice: list[str]) -> np.ndarray:
    """[n, H] k* point forecast using the chosen variant at each horizon."""
    return np.stack([est[c] for c in choice], axis=1)


def error_quantiles(point: np.ndarray, truth: dict, qs=(0.1, 0.9)) -> np.ndarray:
    """[len(qs), H] quantiles of k* errors (truth - forecast) per horizon on unmasked minutes."""
    err = np.where(truth["mask"], truth["y"] - point, np.nan)
    return np.nanquantile(err, qs, axis=0)


def quantile_forecast(point: np.ndarray, eq: np.ndarray) -> np.ndarray:
    """[n, H, 3]: point + 10th-percentile error, point, point + 90th-percentile error."""
    return np.stack([point + eq[0], point, point + eq[1]], axis=-1)
