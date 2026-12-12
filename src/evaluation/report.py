"""Aggregate long-format backtest predictions into evaluation tables and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation import metrics as M


def point_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    mp, cov = M.mape(y, yhat)
    return {"MAE": M.mae(y, yhat), "RMSE": M.rmse(y, yhat), "MAPE": mp, "MAPE_coverage": cov,
            "sMAPE": M.smape(y, yhat), "WAPE": M.wape(y, yhat)}


def add_rmsse(preds: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """Per (model, origin, sku) RMSSE. ``scales`` has columns origin, sku, scale."""
    g = preds.assign(se=(preds["y"] - preds["yhat"]) ** 2).groupby(["model", "origin", "sku"], observed=True)["se"].mean().reset_index()
    g = g.merge(scales, on=["origin", "sku"], how="left")
    g["RMSSE"] = np.sqrt(g["se"] / g["scale"])
    return g.drop(columns="se")


def summary_table(preds: pd.DataFrame, rmsse_df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Point metrics + mean RMSSE grouped by ``by`` (which must include 'model')."""
    rows = []
    for key, g in preds.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        d = dict(zip(by, key)) | point_metrics(g["y"].to_numpy(), g["yhat"].to_numpy())
        r = rmsse_df.merge(g[["model", "origin", "sku"]].drop_duplicates(), on=["model", "origin", "sku"])
        d["RMSSE"] = float(np.nanmean(r["RMSSE"]))
        rows.append(d)
    return pd.DataFrame(rows)


def horizon_bucket(h: pd.Series, buckets: list[list[int]]) -> pd.Series:
    labels = [f"h{a}-{b}" for a, b in buckets]
    return pd.cut(h, bins=[buckets[0][0] - 1] + [b for _, b in buckets], labels=labels)


def wilcoxon_vs(rmsse_df: pd.DataFrame, reference: str, origin: int) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests of per-SKU RMSSE: each model vs ``reference``.

    Holm–Bonferroni correction is applied across the comparisons.
    """
    piv = rmsse_df[rmsse_df["origin"] == origin].pivot(index="sku", columns="model", values="RMSSE").dropna()
    rows = []
    for m in piv.columns:
        if m == reference:
            continue
        d = piv[m] - piv[reference]
        res = stats.wilcoxon(piv[m], piv[reference])
        # effect size and direction consistent with the signed-rank test: matched-pairs rank-biserial correlation
        # r = (R+ - R-) / (R+ + R-) on d = model - reference (zero differences dropped, as in scipy's default);
        # r < 0 means the model has lower RMSSE. The median alone can be ~0 when many SKUs tie.
        nz = d[d != 0]
        rk = stats.rankdata(np.abs(nz))
        r_rb = float((rk[nz.to_numpy() > 0].sum() - rk[nz.to_numpy() < 0].sum()) / rk.sum()) if len(nz) else 0.0
        rows.append({"model": m, "reference": reference, "median_diff": float(d.median()), "mean_diff": float(d.mean()),
                     "rank_biserial": r_rb,
                     "share_better": float((d < 0).mean()), "share_worse": float((d > 0).mean()),
                     "p_value": float(res.pvalue), "n": int(len(d))})
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    k = len(out)
    adj = np.minimum(1, np.maximum.accumulate(out["p_value"].to_numpy() * (k - np.arange(k))))
    out["p_holm"] = adj
    out["direction"] = np.where(out["p_holm"] >= 0.05, "n.s.", np.where(out["rank_biserial"] < 0, "better", "worse"))
    return out.sort_values("rank_biserial").reset_index(drop=True)


def friedman(rmsse_df: pd.DataFrame, origin: int) -> dict[str, float]:
    piv = rmsse_df[rmsse_df["origin"] == origin].pivot(index="sku", columns="model", values="RMSSE").dropna()
    res = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
    ranks = piv.rank(axis=1).mean().sort_values()
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n_skus": int(len(piv)),
            "mean_rank": {k: float(v) for k, v in ranks.items()}}
