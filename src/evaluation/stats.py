"""Statistical comparison of forecasts.

* Diebold & Mariano (1995) test with a Newey–West (Bartlett) long-run variance
  and the Harvey, Leybourne & Newbold (1997) small-sample correction.
* Holm (1979) step-down adjustment for multiple comparisons.
* Paired cluster bootstrap over SKUs for the (adapted) WRMSSE: resampling SKUs
  with replacement and re-aggregating all hierarchy levels, using the *same*
  resample for every model so that differences are paired.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.evaluation import metrics as M


def newey_west_variance(d: np.ndarray, lag: int) -> float:
    """Long-run variance of a series (Bartlett kernel)."""
    d = np.asarray(d, float) - np.mean(d)
    T = len(d)
    s = float(d @ d) / T
    for k in range(1, min(lag, T - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(d[k:] @ d[:-k]) / T
    return max(s, 1e-300)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 7, h: int = 1) -> dict[str, float]:
    """DM test of equal expected loss. Negative statistic = model A has lower loss.

    Returns the HLN-corrected statistic, a two-sided p-value from Student's t
    with T-1 degrees of freedom, and the mean loss differential.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    if T < 3 or np.allclose(d, 0):
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_diff": float(np.mean(d)) if T else 0.0, "T": T}
    dm = d.mean() / np.sqrt(newey_west_variance(d, lag) / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = float(dm * hln)
    return {"dm_stat": stat, "p_value": float(2 * stats.t.sf(abs(stat), T - 1)), "mean_diff": float(d.mean()), "T": T}


def holm(pvalues) -> np.ndarray:
    """Holm-adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    k = len(p)
    order = np.argsort(p)
    adj = np.empty(k)
    adj[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * (k - np.arange(k))))
    return adj


def onehot(groups: np.ndarray) -> np.ndarray:
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return np.eye(inv.max() + 1)[inv]


def wrmsse_from_counts(counts: np.ndarray, y: np.ndarray, f: np.ndarray, train: np.ndarray, rev: np.ndarray,
                       onehots: list[np.ndarray]) -> float:
    """Adapted WRMSSE of a (re)sampled set of SKUs given multiplicity ``counts``.

    With ``counts = 1`` this equals ``metrics.wrmsse`` (verified in tests).
    ``onehots`` holds one (n, k) group-membership matrix per hierarchy level.
    """
    vals = []
    for G in onehots:
        if G.shape[0] == G.shape[1] and np.array_equal(G, np.eye(G.shape[0])):  # bottom (SKU) level: weights only
            r = M.rmsse(y, f, M.rmsse_scale(train))
            w = counts * rev
            ok = np.isfinite(r) & (w > 0)
            vals.append(float(np.sum(w[ok] * r[ok]) / w[ok].sum()) if ok.any() else np.nan)
            continue
        W = G * counts[:, None]
        keep = W.sum(axis=0) > 0
        W = W[:, keep]
        ya, fa, ta, ra = W.T @ y, W.T @ f, W.T @ train, W.T @ rev
        w = ra / ra.sum() if ra.sum() > 0 else np.full(len(ra), 1 / len(ra))
        r = M.rmsse(ya, fa, M.rmsse_scale(ta))
        ok = np.isfinite(r)
        vals.append(float(np.sum(w[ok] * r[ok]) / w[ok].sum()) if ok.any() else np.nan)
    return float(np.nanmean(vals))


def paired_bootstrap_wrmsse(windows: list[dict], models: list[str], n_boot: int = 500, seed: int = 42,
                            alpha: float = 0.05) -> dict[str, np.ndarray]:
    """Bootstrap distribution of the mean (over windows) WRMSSE per model.

    ``windows``: one dict per test origin with keys ``y`` (n,H), ``train`` (n,T),
    ``rev`` (n,), ``onehots`` (list) and ``f`` (dict model -> (n,H) forecast).
    The same SKU resample is used for all models and windows (paired).
    Returns ``{model: array(n_boot)}``.
    """
    rng = np.random.default_rng(seed)
    n = windows[0]["y"].shape[0]
    out = {m: np.empty(n_boot) for m in models}
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for m in models:
            out[m][b] = np.mean([wrmsse_from_counts(counts, w["y"], w["f"][m], w["train"], w["rev"], w["onehots"]) for w in windows])
    return out


def ljung_box_p(x: np.ndarray, lags: int = 7) -> float:
    """Ljung–Box p-value for autocorrelation up to ``lags``."""
    x = np.asarray(x, float) - np.mean(x)
    T = len(x)
    denom = float(x @ x)
    if T <= lags + 1 or denom == 0:
        return float("nan")
    q = T * (T + 2) * sum((float(x[k:] @ x[:-k]) / denom) ** 2 / (T - k) for k in range(1, lags + 1))
    return float(stats.chi2.sf(q, lags))
