"""Evaluation of a backtest run: tables, statistical tests, residual analysis, figures.

Headline results use the TEST origins only; validation origins (used for
tuning) are reported separately. Outputs go to ``experiments/results/``
(regenerated from scratch, tracked in git) and ``reports/figures/``.

Model-selection rule (DECISION_LOG D-026, fixed before the final run):
1. Primary metric: adapted WRMSSE, mean over the test origins.
2. A model is declared *worse* than the lowest-WRMSSE model only if BOTH the
   paired SKU-bootstrap 95% CI of the WRMSSE difference excludes 0 AND the
   Diebold-Mariano test on the revenue-weighted scaled squared error is
   significant after Holm correction (alpha = 0.05). Models not declared worse
   form the top group.
3. Within the top group the recommended model has the best mean rank over
   RMSSE, WAPE, MAE and |bias|; ties are broken by lower compute time.

Usage: python scripts/evaluate.py [--tag v2] [--ablation-tag v2-ablation] [--n-boot 500]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

from src.evaluation import metrics as M  # noqa: E402
from src.evaluation import stats as S  # noqa: E402
from src.evaluation.report import add_rmsse, horizon_bucket, point_metrics, wilcoxon_vs  # noqa: E402
from src.forecasting.backtest import train_revenue  # noqa: E402
from src.forecasting.data_access import level_groups, load_panel  # noqa: E402
from src.models.registry import ABLATIONS, MAIN_MODELS, model_label  # noqa: E402
from src.utils.config import artifacts_dir, load_config, resolve_path  # noqa: E402
from src.utils.plotting import SERIES, TEXT2, apply_style  # noqa: E402

COLORS = {m: SERIES[i % len(SERIES)] for i, m in enumerate(MAIN_MODELS)}  # colour follows the model, never its rank
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_run(tag: str):
    d = artifacts_dir() / "results" / tag
    if not d.exists():
        raise FileNotFoundError(f"No results for run '{tag}' in {d}")
    preds = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("predictions_*.parquet"))], ignore_index=True)
    runs = [r for f in sorted(d.glob("runs_*.json")) for r in json.loads(f.read_text())]
    extras: dict = {}
    for f in d.glob("extras_*.json"):
        for k, v in json.loads(f.read_text()).items():
            extras.setdefault(k, {}).update(v)
    preds["model"] = preds["model"].astype(str)
    preds["sku"] = preds["sku"].astype(str)
    scales = pd.read_parquet(d / "scales.parquet")
    scales["sku"] = scales["sku"].astype(str)
    rcfg = json.loads((d / "config.json").read_text())
    return preds, scales, runs, extras, rcfg


def matrix(preds: pd.DataFrame, model: str, origin: int, sku_ids: np.ndarray, col: str = "yhat") -> np.ndarray:
    g = preds[(preds["model"] == model) & (preds["origin"] == origin)]
    return g.pivot(index="sku", columns="h", values=col).reindex(sku_ids).to_numpy(float)


def fmt_table(df: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    out = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "–")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in out.to_numpy())


def fmt_p(p: float) -> str:
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def main() -> None:
    cfg = load_config()
    latest = artifacts_dir() / "LATEST_RUN"
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=latest.read_text().strip() if latest.exists() else "v2")
    ap.add_argument("--ablation-tag", default=None)
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()
    abl_tag = args.ablation_tag or f"{args.tag}-ablation"
    apply_style()
    OUT = resolve_path("experiments/results")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*"):  # regenerate from scratch (previous versions live in git history)
        if f.is_file():
            f.unlink()
    FIG = resolve_path(cfg["paths"]["figures_dir"])
    H = cfg["experiment"]["horizon"]

    preds_all, scales, runs, extras, rcfg = load_run(args.tag)
    panel = load_panel()
    in_run = set(preds_all["sku"].unique())
    if len(in_run) < panel.n_skus:  # development runs on a SKU subset
        panel = panel.select([s for s in panel.sku_ids if s in in_run])
    levels = level_groups(panel)
    onehots = [S.onehot(g) for g in levels.values()]
    split = rcfg["split"]
    test_o, val_o = [int(o) for o in split["test"]], [int(o) for o in split["validation"]]
    meta = panel.meta
    models = [m for m in MAIN_MODELS if m in preds_all["model"].unique()]
    date_of = {int(o): str(panel.dates[int(o)].date()) for o in test_o + val_o}

    runs_df = pd.DataFrame([{"model": r["model"], "origin": int(r["origin"]), "origin_date": r["origin_date"],
                             "split": "test" if int(r["origin"]) in test_o else "validation",
                             "train_time_s": r["train_time_s"], "infer_time_s": r["infer_time_s"], **r["metrics"]} for r in runs])
    runs_df = runs_df.drop_duplicates(["model", "origin"], keep="last")
    runs_df.to_csv(OUT / "runs_all_origins.csv", index=False)
    rt = runs_df[runs_df.split == "test"]

    P = preds_all[preds_all["origin"].isin(test_o) & preds_all["model"].isin(models)].copy()
    P = P.merge(meta[["demand_class", "volume_tier"]], left_on="sku", right_index=True, how="left")
    P["bucket"] = horizon_bucket(P["h"], cfg["experiment"]["horizon_buckets"]).astype(str)
    P["dow"] = pd.to_datetime(P["date"]).dt.dayofweek
    rmsse_df = add_rmsse(P, scales[["origin", "sku", "scale"]])

    # ---- per-window matrices (bootstrap, DM, cumulative horizons) -----------------
    windows = []
    for o in test_o:
        hist = panel.truncate(o)
        windows.append({"origin": o, "y": panel.Y[:, o + 1: o + 1 + H].astype(float), "train": hist.Y.astype(float),
                        "rev": train_revenue(hist).astype(float), "onehots": onehots,
                        "scale": M.rmsse_scale(hist.Y), "dates": panel.dates[o + 1: o + 1 + H],
                        "open": panel.shop_total[o + 1: o + 1 + H] > 0,
                        "f": {m: matrix(preds_all, m, o, panel.sku_ids) for m in models}})

    # ---- A. main table (pooled over test origins) ----------------------------------
    rows = []
    for m in models:
        g = P[P.model == m]
        r = rt[rt.model == m].sort_values("origin")
        rows.append({"model": m, "label": model_label(m),
                     **point_metrics(g["y"].to_numpy(), g["yhat"].to_numpy()),
                     "RMSSE": float(rmsse_df[rmsse_df.model == m]["RMSSE"].mean()),
                     "WRMSSE": float(r["WRMSSE"].mean()), "WRMSSE_sd": float(r["WRMSSE"].std()),
                     "WRMSSE_by_origin": " / ".join(f"{v:.3f}" for v in r["WRMSSE"]),
                     "bias": float((g.yhat.sum() - g.y.sum()) / g.y.sum()),
                     "train_s": float(r["train_time_s"].mean()), "infer_s": float(r["infer_time_s"].mean())})
    main_t = pd.DataFrame(rows)

    # ---- B. paired SKU bootstrap of WRMSSE -------------------------------------------
    point = {m: float(np.mean([S.wrmsse_from_counts(np.ones(panel.n_skus), w["y"], w["f"][m], w["train"], w["rev"], onehots)
                               for w in windows])) for m in models}
    for m in models:  # the bootstrap re-implementation must reproduce the backtest metric
        assert abs(point[m] - main_t.set_index("model").loc[m, "WRMSSE"]) < 1e-6, (m, point[m])
    boot = S.paired_bootstrap_wrmsse(windows, models, n_boot=args.n_boot, seed=cfg["seed"])
    best = min(point, key=point.get)
    main_t["WRMSSE_ci_low"] = main_t.model.map(lambda m: np.percentile(boot[m], 2.5))
    main_t["WRMSSE_ci_high"] = main_t.model.map(lambda m: np.percentile(boot[m], 97.5))
    main_t["diff_vs_best"] = main_t.model.map(lambda m: point[m] - point[best])
    main_t["diff_ci_low"] = main_t.model.map(lambda m: np.percentile(boot[m] - boot[best], 2.5))
    main_t["diff_ci_high"] = main_t.model.map(lambda m: np.percentile(boot[m] - boot[best], 97.5))

    # ---- C. Diebold-Mariano (daily loss series over the test windows, open days) --------
    def loss_series(f_key: str, m: str, include_closed: bool = False, wins=None) -> tuple[np.ndarray, np.ndarray]:
        lw, lt = [], []
        for w in (wins or windows):
            f = w["f"][m] if f_key == "main" else w[f_key][m]
            ok = np.isfinite(w["scale"]) & (w["scale"] > 0)
            wt = np.where(ok, w["rev"], 0.0)
            wt = wt / wt.sum()
            se = np.where(ok[:, None], (w["y"] - f) ** 2 / np.where(ok, w["scale"], 1.0)[:, None], 0.0)
            tot_scale = M.rmsse_scale(w["train"].sum(axis=0, keepdims=True))[0]
            tl = (w["y"].sum(0) - f.sum(0)) ** 2 / tot_scale
            keep = np.ones(H, bool) if include_closed else w["open"]
            lw.append((wt[:, None] * se).sum(0)[keep]); lt.append(tl[keep])
        return np.concatenate(lw), np.concatenate(lt)

    losses = {m: loss_series("main", m) for m in models}
    dm_rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            r1 = S.diebold_mariano(losses[a][0], losses[b][0], lag=7)
            r2 = S.diebold_mariano(losses[a][1], losses[b][1], lag=7)
            dm_rows.append({"model_a": a, "model_b": b, "dm_weighted": r1["dm_stat"], "p_weighted": r1["p_value"],
                            "dm_total": r2["dm_stat"], "p_total": r2["p_value"], "T": r1["T"]})
    dm = pd.DataFrame(dm_rows)
    dm["p_weighted_holm"] = S.holm(dm["p_weighted"])
    dm["p_total_holm"] = S.holm(dm["p_total"])
    dm.to_csv(OUT / "dm_tests_pairwise.csv", index=False)

    def dm_vs(m: str, ref: str) -> pd.Series:
        r = dm[((dm.model_a == m) & (dm.model_b == ref)) | ((dm.model_a == ref) & (dm.model_b == m))].iloc[0]
        sign = 1 if r.model_a == m else -1
        return pd.Series({"dm_vs_best": sign * r.dm_weighted, "p_holm_vs_best": r.p_weighted_holm})

    dmb = main_t.model.apply(lambda m: dm_vs(m, best) if m != best else pd.Series({"dm_vs_best": 0.0, "p_holm_vs_best": 1.0}))
    main_t = pd.concat([main_t, dmb], axis=1)
    main_t["declared_worse"] = (main_t.diff_ci_low > 0) & (main_t.p_holm_vs_best < 0.05)
    main_t = main_t.sort_values("WRMSSE").reset_index(drop=True)
    main_t.to_csv(OUT / "table_main_test.csv", index=False)

    # ---- D. Wilcoxon (per-SKU RMSSE, pooled SKU-origins) & Friedman ---------------------
    pooled = rmsse_df.assign(sku=rmsse_df["sku"] + "@" + rmsse_df["origin"].astype(str), origin=0)
    ref = "arima" if "arima" in models else "seasonal_naive"  # strongest classical reference
    w_ref = wilcoxon_vs(pooled, ref, 0)
    w_best = wilcoxon_vs(pooled, best, 0)
    w_ref.to_csv(OUT / f"wilcoxon_vs_{ref}.csv", index=False)  # rank_biserial < 0: model better than reference
    w_best.to_csv(OUT / f"wilcoxon_vs_{best}.csv", index=False)
    piv = pooled.pivot(index="sku", columns="model", values="RMSSE").dropna()
    fr = sps.friedmanchisquare(*[piv[c] for c in piv.columns])
    ranks = piv.rank(axis=1).mean().sort_values()
    tests = {"friedman": {"statistic": float(fr.statistic), "p_value": float(fr.pvalue), "n": int(len(piv)),
                          "mean_rank": {k: float(v) for k, v in ranks.items()}},
             "dm_settings": {"loss_weighted": "revenue-weighted scaled squared error (SKU level of WRMSSE)",
                             "loss_total": "scaled squared error of the total (all-SKU) series",
                             "days": "open days of the test windows", "hac_lag": 7, "hln_h": 1}}
    (OUT / "statistical_tests.json").write_text(json.dumps(tests, indent=2))

    # ---- E. horizon: buckets and cumulative 7/14/28 ------------------------------------
    hb_rows = []
    for (m, b), g in P.groupby(["model", "bucket"]):
        r = (g.assign(se=(g.y - g.yhat) ** 2).groupby(["origin", "sku"])["se"].mean().reset_index()
             .merge(scales, on=["origin", "sku"]))
        hb_rows.append({"model": m, "bucket": b, "WAPE": M.wape(g.y, g.yhat), "MAE": M.mae(g.y, g.yhat),
                        "RMSSE": float(np.nanmean(np.sqrt(r.se / r.scale).replace(np.inf, np.nan)))})
    hb = pd.DataFrame(hb_rows)
    hb.to_csv(OUT / "table_by_horizon_bucket.csv", index=False)
    cum_rows = []
    for Hc in (7, 14, 28):
        for m in models:
            wr = [M.wrmsse(w["y"][:, :Hc], w["f"][m][:, :Hc], w["train"], w["rev"], levels)[0] for w in windows]
            yy = np.concatenate([w["y"][:, :Hc].ravel() for w in windows])
            ff = np.concatenate([w["f"][m][:, :Hc].ravel() for w in windows])
            rr = np.concatenate([M.rmsse(w["y"][:, :Hc], w["f"][m][:, :Hc], w["scale"]) for w in windows])
            cum_rows.append({"horizon": Hc, "model": m, "WRMSSE": float(np.mean(wr)), "RMSSE": float(np.nanmean(rr[np.isfinite(rr)])),
                             "WAPE": M.wape(yy, ff), "MAE": M.mae(yy, ff)})
    cum = pd.DataFrame(cum_rows)
    cum.to_csv(OUT / "table_cumulative_horizon.csv", index=False)
    per_h = P.groupby(["model", "h"]).apply(lambda g: M.wape(g.y, g.yhat), include_groups=False).rename("WAPE").reset_index()
    per_h.to_csv(OUT / "wape_by_h.csv", index=False)

    # ---- F. demand class / volume tier ----------------------------------------------
    rm = rmsse_df.merge(meta[["demand_class", "volume_tier"]], left_on="sku", right_index=True)
    by_class = rm.groupby(["model", "demand_class"])["RMSSE"].agg(["mean", "median", "count"]).reset_index()
    by_tier = rm.groupby(["model", "volume_tier"])["RMSSE"].agg(["mean", "median", "count"]).reset_index()
    by_class.to_csv(OUT / "table_by_demand_class.csv", index=False)
    by_tier.to_csv(OUT / "table_by_volume_tier.csv", index=False)
    best_sku = rm.loc[rm.groupby(["origin", "sku"])["RMSSE"].idxmin(), "model"].value_counts(normalize=True)
    best_sku.rename("share_of_sku_origins_best").to_csv(OUT / "share_best_per_sku.csv")

    # ---- G. residual analysis -------------------------------------------------------
    res_rows, dow_rows = [], []
    for m in models:
        g = P[P.model == m]
        err = g.yhat - g.y
        se = np.sort((err ** 2).to_numpy())[::-1]
        top1 = se[: max(1, len(se) // 100)].sum() / se.sum()
        agg_res = np.concatenate([w["f"][m].sum(0)[w["open"]] - w["y"].sum(0)[w["open"]] for w in windows])
        cls_bias = g.groupby("volume_tier").apply(lambda d: (d.yhat.sum() - d.y.sum()) / d.y.sum(), include_groups=False)
        res_rows.append({"model": m, "bias": float(err.sum() / g.y.sum()),
                         "share_sq_error_top1pct_points": float(top1),
                         "ljung_box_p_total_residual_lag7": S.ljung_box_p(agg_res, 7),
                         "closed_day_forecast_share": float(g.loc[~g["date"].isin(panel.dates[panel.shop_total > 0]), "yhat"].sum() / g.yhat.sum()),
                         **{f"bias_{k}_volume": float(v) for k, v in cls_bias.items()}})
        for d, gd in g[g.dow != 5].groupby("dow"):
            dow_rows.append({"model": m, "dow": DOW[d], "bias": float((gd.yhat.sum() - gd.y.sum()) / gd.y.sum())})
    resid = pd.DataFrame(res_rows)
    resid.to_csv(OUT / "residual_analysis.csv", index=False)
    dow_bias = pd.DataFrame(dow_rows)
    dow_bias.to_csv(OUT / "bias_by_weekday.csv", index=False)

    # ---- H. ablation study -----------------------------------------------------------
    abl = pd.DataFrame()
    abl_dir = artifacts_dir() / "results" / abl_tag
    if abl_dir.exists():
        ap_, asc, aruns, _, _ = load_run(abl_tag)
        ar = pd.DataFrame([{"model": r["model"], "origin": int(r["origin"]), **r["metrics"]} for r in aruns])
        abl_rows = []
        for v, (base, change) in ABLATIONS.items():
            if v not in ap_["model"].unique() or base not in models:
                continue
            wins_v = [{**w, "fv": {v: matrix(ap_, v, w["origin"], panel.sku_ids), base: w["f"][base]}} for w in windows]
            lv = loss_series("fv", v, include_closed=True, wins=wins_v)[0]
            lb = loss_series("fv", base, include_closed=True, wins=wins_v)[0]
            d = S.diebold_mariano(lv, lb, lag=7)
            gv = ap_[(ap_.model == v) & ap_.origin.isin(test_o)]
            rv = add_rmsse(gv, asc[["origin", "sku", "scale"]])["RMSSE"].mean()
            wv = ar[(ar.model == v) & ar.origin.isin(test_o)]["WRMSSE"].mean()
            b = main_t.set_index("model").loc[base]
            abl_rows.append({"variant": v, "base": base, "change": json.dumps(change), "WRMSSE": wv, "WRMSSE_base": b.WRMSSE,
                             "delta_WRMSSE": wv - b.WRMSSE, "RMSSE": rv, "delta_RMSSE": rv - b.RMSSE,
                             "WAPE": M.wape(gv.y, gv.yhat), "delta_WAPE": M.wape(gv.y, gv.yhat) - b.WAPE,
                             "dm_stat_vs_base": d["dm_stat"], "p_value": d["p_value"]})
        abl = pd.DataFrame(abl_rows)
        if len(abl):
            abl["p_holm"] = S.holm(abl["p_value"])
            abl.to_csv(OUT / "ablation_study.csv", index=False)

    # ---- I. validation origins (tuning) -----------------------------------------------
    val = (runs_df[(runs_df.split == "validation") & runs_df.model.isin(models)]
           .groupby("model")[["WRMSSE", "RMSSE", "WAPE", "MAE"]].mean().reindex(models).reset_index())
    val.to_csv(OUT / "table_validation.csv", index=False)

    # ---- J. model selection ---------------------------------------------------------
    top = main_t[~main_t.declared_worse].copy()
    top["abs_bias"] = top.bias.abs()
    rank_cols = ["RMSSE", "WAPE", "MAE", "abs_bias"]
    top["mean_rank"] = top[rank_cols].rank().mean(axis=1)
    top["compute_s"] = top.train_s + top.infer_s
    top = top.sort_values(["mean_rank", "compute_s"])
    selection = {
        "rule": __doc__.split("Model-selection rule")[1].split("Usage:")[0].strip(),
        "lowest_wrmsse": best, "top_group": top.model.tolist(),
        "recommended": top.model.iloc[0],
        "top_group_table": top[["model", "WRMSSE", "RMSSE", "WAPE", "MAE", "abs_bias", "mean_rank", "compute_s"]].to_dict(orient="records"),
    }
    (OUT / "model_selection.json").write_text(json.dumps(selection, indent=2, default=float))

    # ---- feature importance --------------------------------------------------------
    fi = extras.get("feature_importance", {}).get(f"lightgbm@{test_o[-1]}")
    if fi:
        pd.Series(fi).rename("importance").to_csv(OUT / "lightgbm_feature_importance.csv")

    # ---- K. figures -----------------------------------------------------------------
    t = main_t.sort_values("WRMSSE")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ylab = [model_label(m) for m in t.model][::-1]
    ax.errorbar(t.WRMSSE[::-1], range(len(t)), xerr=[(t.WRMSSE - t.WRMSSE_ci_low)[::-1], (t.WRMSSE_ci_high - t.WRMSSE)[::-1]],
                fmt="none", ecolor="#8a8a8a", elinewidth=1.5, capsize=3)
    ax.scatter(t.WRMSSE[::-1], range(len(t)), s=64, color=[COLORS[m] for m in t.model][::-1], zorder=3, edgecolor="white", linewidth=2)
    for y, (v, hi) in enumerate(zip(t.WRMSSE[::-1], t.WRMSSE_ci_high[::-1])):
        ax.text(hi, y, f"  {v:.3f}", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(t)), ylab)
    ax.set_xlabel("WRMSSE, mean over 3 test origins (lower is better); bars = 95% SKU-bootstrap CI")
    ax.set_title("Forecast accuracy on the test windows")
    fig.savefig(FIG / "11_wrmsse_test.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for m in models:
        g = per_h[per_h.model == m]
        ax.plot(g.h, g.WAPE, color=COLORS[m], lw=1.6, label=model_label(m))
    ax.set_xlabel("Horizon (days ahead)"); ax.set_ylabel("WAPE"); ax.set_title("WAPE by forecast horizon (3 test origins pooled)")
    ax.legend(ncol=2, fontsize=8)
    ax.text(0.01, -0.2, "Gaps = Saturdays (shop closed, WAPE undefined). Origins are Thursdays: h = 3, 10, 17, 24 are Sundays.",
            transform=ax.transAxes, fontsize=8, color=TEXT2)
    fig.savefig(FIG / "10_wape_by_horizon.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    comp = main_t.train_s + main_t.infer_s
    ax.scatter(comp, main_t.WRMSSE, s=64, color=[COLORS[m] for m in main_t.model], edgecolor="white", linewidth=2, zorder=3)
    placed: list[tuple[float, float, int]] = []
    for c, w, m in sorted(zip(comp, main_t.WRMSSE, main_t.model), key=lambda x: -x[1]):
        dy = 3
        for pc, pw, pdy in placed:  # nudge labels of nearby points downwards
            if abs(np.log10(c + 0.1) - np.log10(pc + 0.1)) < 0.4 and abs(w - pw) < 0.015:
                dy = min(dy, pdy - 11)
        placed.append((c, w, dy))
        ax.annotate(model_label(m), (c, w), fontsize=8, xytext=(6, dy), textcoords="offset points", color=TEXT2)
    ax.set_xscale("symlog", linthresh=0.1); ax.margins(x=0.12); ax.set_xlabel("Fit + predict time per origin (s, symlog)")
    ax.set_ylabel("WRMSSE (test mean)"); ax.set_title("Accuracy vs computational cost")
    fig.savefig(FIG / "12_accuracy_vs_cost.png"); plt.close(fig)

    if fi:
        top_fi = pd.Series(fi).head(15)[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(top_fi.index, top_fi.values, color=COLORS["lightgbm"], height=0.6)
        ax.set_title("LightGBM feature importance (split share, last test origin)")
        fig.savefig(FIG / "13_lightgbm_importance.png"); plt.close(fig)

    show = [m for m in ["seasonal_naive", "arima", "lightgbm", "lstm"] if m in models]
    tp = P[P.origin == test_o[-1]]
    top_skus = meta.nlargest(3, "mean_daily_sales").index
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, s_ in zip(axes, top_skus):
        g = tp[tp.sku == s_]
        a = g[g.model == show[0]].sort_values("date")
        ax.plot(a.date, a.y, color="#191919", lw=2, label="Actual")
        for m in show:
            gm = g[g.model == m].sort_values("date")
            ax.plot(gm.date, gm.yhat, color=COLORS[m], lw=1.4, label=model_label(m))
        ax.set_title(f"{s_} — {meta.loc[s_, 'description'][:40]}", fontsize=10)
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[0].legend(ncol=5, fontsize=8); fig.savefig(FIG / "14_example_forecasts.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for w in windows:
        ax.plot(w["dates"], w["y"].sum(0), color="#191919", lw=2, label="Actual" if w is windows[0] else None)
        for m in [best] + [x for x in ["arima", "lightgbm"] if x != best and x in models]:
            ax.plot(w["dates"], w["f"][m].sum(0), color=COLORS[m], lw=1.4, label=model_label(m) if w is windows[0] else None)
        ax.axvline(w["dates"][0], color="#bbbbbb", lw=1, ls="--")
    ax.set_title("Total daily demand of the modelled SKUs: actual vs forecasts (each test window starts at a dashed line)")
    ax.set_ylabel("Units / day"); ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.savefig(FIG / "17_total_demand_forecasts.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for m in models:
        g = dow_bias[dow_bias.model == m].set_index("dow").reindex([d for d in DOW if d != "Sat"])
        ax.plot(g.index, g.bias, marker="o", ms=8, color=COLORS[m], lw=1.6, label=model_label(m), markeredgecolor="white")
    ax.axhline(0, color="#8a8a8a", lw=1)
    ax.set_ylabel("Relative bias (Σŷ − Σy) / Σy"); ax.set_title("Forecast bias by weekday (test windows, Saturdays closed)")
    ax.legend(ncol=2, fontsize=8); fig.savefig(FIG / "18_bias_by_weekday.png"); plt.close(fig)

    if len(abl):
        fig, ax = plt.subplots(figsize=(8, 3.8))
        a = abl.sort_values("delta_WRMSSE")
        ax.barh([model_label(v) for v in a.variant], a.delta_WRMSSE, color=[COLORS[b] for b in a.base], height=0.6)
        for y, v in enumerate(a.delta_WRMSSE):
            ax.text(v, y, f" {v:+.3f} " if v >= 0 else f"{v:+.3f}  ", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=TEXT2)
        ax.margins(x=0.12)
        ax.axvline(0, color="#8a8a8a", lw=1)
        ax.set_xlabel("Δ WRMSSE vs the full model (positive = removing the component hurts)")
        ax.set_title("Ablation study (3 test origins)")
        fig.savefig(FIG / "19_ablation.png"); plt.close(fig)

    # ---- L. RESULTS.md + summary.json -----------------------------------------------------
    mt = main_t.assign(Model=main_t.label, CI=main_t.apply(lambda r: f"[{r.WRMSSE_ci_low:.3f}, {r.WRMSSE_ci_high:.3f}]", axis=1),
                       Worse=main_t.declared_worse.map({True: "yes", False: "no"}))
    cum_piv = cum.pivot(index="model", columns="horizon", values="WRMSSE").reindex(models)
    cum_piv.columns = [f"H={c}" for c in cum_piv.columns]
    bucket_order = [f"h{a}-{b}" for a, b in cfg["experiment"]["horizon_buckets"]]
    hb_piv = hb.pivot(index="model", columns="bucket", values="RMSSE").reindex(models)[bucket_order]
    cls_piv = by_class.pivot(index="model", columns="demand_class", values="mean").reindex(models)
    tier_piv = by_tier.pivot(index="model", columns="volume_tier", values="mean").reindex(models)[["low", "medium", "high"]]
    dmb_t = dm.assign(pair=dm.model_a + " vs " + dm.model_b)
    md = [f"# Experiment results — run `{args.tag}`\n",
          f"Auto-generated by `scripts/evaluate.py`. {panel.n_skus} SKUs; test origins: "
          + ", ".join(date_of[o] for o in test_o) + f" (horizon {H} days each); validation origins (tuning only): "
          + ", ".join(date_of[o] for o in val_o) + ".\n",
          "WRMSSE is the **adapted 3-level** version (total, demand class, SKU), not the official 12-level M5 score. "
          "MAPE uses points with y > 0 only (coverage column). All models use the same operating calendar (closed days = 0).\n",
          "## 1. Main comparison (3 test origins)\n",
          fmt_table(mt, ["Model", "WRMSSE", "CI", "RMSSE", "WAPE", "MAE", "RMSE", "MAPE", "bias", "train_s", "infer_s", "Worse"]),
          f"\n`CI` = 95% paired SKU-bootstrap interval ({args.n_boot} resamples). `Worse` = declared worse than the lowest-WRMSSE model "
          f"(`{best}`) by both the bootstrap CI of the difference and the Holm-adjusted Diebold-Mariano test.\n",
          "## 2. Model selection\n",
          f"Lowest WRMSSE: **{model_label(best)}**. Top group (not declared worse): {', '.join(model_label(m) for m in selection['top_group'])}. "
          f"Recommended (best mean rank over RMSSE, WAPE, MAE, |bias| within the top group): **{model_label(selection['recommended'])}**.\n",
          "## 3. Diebold-Mariano tests (pairwise, Holm-adjusted)\n",
          fmt_table(dmb_t.assign(p_w=dmb_t.p_weighted_holm.map(fmt_p), p_t=dmb_t.p_total_holm.map(fmt_p)),
                    ["pair", "dm_weighted", "p_w", "dm_total", "p_t", "T"], 2),
          "\nNegative statistic = first model has lower loss. `weighted`: revenue-weighted scaled squared error of the SKUs; "
          "`total`: scaled squared error of the aggregate series. Open days of the three test windows, Newey-West lag 7.\n",
          f"## 4. Wilcoxon signed-rank on per-SKU RMSSE vs {model_label(ref)} (pooled SKU-origins, Holm)\n",
          fmt_table(w_ref, ["model", "rank_biserial", "mean_diff", "median_diff", "share_better", "share_worse", "p_holm", "direction", "n"], 4),
          f"\nFriedman test: χ² = {fr.statistic:.1f}, p = {fr.pvalue:.2e}, n = {len(piv)}. Mean ranks: "
          + ", ".join(f"{k} {v:.2f}" for k, v in ranks.items()) + "\n",
          "## 5. Horizon\n", "WRMSSE over the first H days of each 28-day forecast:\n",
          fmt_table(cum_piv.reset_index(), ["model", *cum_piv.columns]),
          "\nMean RMSSE by horizon bucket:\n", fmt_table(hb_piv.reset_index(), ["model", *bucket_order]),
          "\n## 6. Demand class and volume tier (mean RMSSE)\n", fmt_table(cls_piv.reset_index(), ["model", *cls_piv.columns]),
          "\n", fmt_table(tier_piv.reset_index(), ["model", "low", "medium", "high"]),
          "\n## 7. Residual analysis\n",
          fmt_table(resid, ["model", "bias", "bias_low_volume", "bias_medium_volume", "bias_high_volume",
                            "share_sq_error_top1pct_points", "ljung_box_p_total_residual_lag7"], 3),
          "\n`share_sq_error_top1pct_points`: share of the total squared error caused by the 1% largest errors (spikes). "
          "Ljung-Box on the daily aggregate residual (open days): small p = remaining serial structure.\n",
          "## 8. Ablation study (3 test origins)\n",
          fmt_table(abl.assign(Variant=abl.variant.map(model_label)), ["Variant", "base", "WRMSSE", "WRMSSE_base", "delta_WRMSSE",
                    "delta_RMSSE", "delta_WAPE", "dm_stat_vs_base", "p_holm"], 3) if len(abl) else "Ablation run not found.",
          "\nPositive delta = the variant is worse than the full model. DM test on all days (closed days included).\n",
          "## 9. Validation origins (used for tuning; not for model selection)\n",
          fmt_table(val, ["model", "WRMSSE", "RMSSE", "WAPE", "MAE"]),
          ]
    (OUT / "RESULTS.md").write_text("\n".join(md))
    summary = {"tag": args.tag, "ablation_tag": abl_tag if len(abl) else None, "n_skus": int(panel.n_skus),
               "test_origins": [date_of[o] for o in test_o], "validation_origins": [date_of[o] for o in val_o],
               "lowest_wrmsse": best, "recommended": selection["recommended"], "top_group": selection["top_group"],
               "table_main": main_t.drop(columns=["label"]).to_dict(orient="records"),
               "cumulative_horizon": cum.to_dict(orient="records"),
               "ablation": abl.to_dict(orient="records") if len(abl) else [],
               "friedman": tests["friedman"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print((OUT / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
