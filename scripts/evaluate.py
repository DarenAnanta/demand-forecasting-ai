"""Build evaluation tables, statistical tests and figures from a backtest run.

Writes small, reviewable outputs to ``experiments/results/`` (tracked in git)
and figures to ``reports/figures/``.

Usage: python scripts/evaluate.py [--tag main]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation import metrics as M  # noqa: E402
from src.evaluation.report import add_rmsse, friedman, horizon_bucket, summary_table, wilcoxon_vs  # noqa: E402
from src.models.registry import MODEL_INFO  # noqa: E402
from src.utils.config import artifacts_dir, load_config, resolve_path  # noqa: E402
from src.utils.plotting import SERIES, TEXT2, apply_style  # noqa: E402

ORDER = list(MODEL_INFO)


def load_run(tag: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], dict]:
    d = artifacts_dir() / "results" / tag
    preds = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("predictions_*.parquet"))], ignore_index=True)
    runs = [r for f in sorted(d.glob("runs_*.json")) for r in json.loads(f.read_text())]
    extras: dict = {}
    for f in d.glob("extras_*.json"):
        for k, v in json.loads(f.read_text()).items():
            extras.setdefault(k, {}).update(v)
    preds["model"] = preds["model"].astype(str)
    preds["sku"] = preds["sku"].astype(str)
    return preds, pd.read_parquet(d / "scales.parquet"), runs, extras


def fmt_table(df: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    out = df[cols].copy()
    for c in cols:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "–")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in out.to_numpy())


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=(artifacts_dir() / "LATEST_RUN").read_text().strip() if (artifacts_dir() / "LATEST_RUN").exists() else "main")
    args = ap.parse_args()
    apply_style()
    OUT = resolve_path("experiments/results"); OUT.mkdir(parents=True, exist_ok=True)
    FIG = resolve_path(cfg["paths"]["figures_dir"])

    preds, scales, runs, extras = load_run(args.tag)
    scales["sku"] = scales["sku"].astype(str)
    meta = pd.read_parquet(resolve_path(cfg["paths"]["processed_dir"]) / "sku_meta.parquet")
    preds = preds.merge(meta[["demand_class", "volume_tier"]], left_on="sku", right_index=True, how="left")
    preds["bucket"] = horizon_bucket(preds["h"], cfg["experiment"]["horizon_buckets"]).astype(str)
    origins = sorted(preds["origin"].unique())
    test_o = origins[-1]
    models = [m for m in ORDER if m in preds["model"].unique()]
    rmsse_df = add_rmsse(preds, scales[["origin", "sku", "scale"]])

    runs_df = pd.DataFrame([{"model": r["model"], "origin": r["origin"], "origin_date": r["origin_date"],
                             "train_time_s": r["train_time_s"], "infer_time_s": r["infer_time_s"], **r["metrics"]} for r in runs])
    runs_df = runs_df.drop_duplicates(["model", "origin"], keep="last")
    runs_df["family"] = runs_df["model"].map(lambda m: MODEL_INFO[m]["family"])
    runs_df.to_csv(OUT / "runs_all_origins.csv", index=False)

    # (a) test-origin table ----------------------------------------------------
    test = runs_df[runs_df["origin"] == test_o].set_index("model").loc[models].reset_index()
    test.to_csv(OUT / "table_test_origin.csv", index=False)
    # forecast bias: (Σŷ − Σy) / Σy per model and origin (positive = over-forecast)
    bias = preds.groupby(["model", "origin"]).apply(lambda g: (g.yhat.sum() - g.y.sum()) / g.y.sum(), include_groups=False).rename("bias").reset_index()
    bias_piv = bias.pivot(index="model", columns="origin", values="bias").loc[models]
    bias_piv.columns = [str(pd.Timestamp(runs_df.loc[runs_df.origin == c, "origin_date"].iloc[0]).date()) for c in bias_piv.columns]
    bias_piv.to_csv(OUT / "forecast_bias.csv")
    # (b) mean ± std across origins
    agg = runs_df.groupby("model").agg(WRMSSE_mean=("WRMSSE", "mean"), WRMSSE_std=("WRMSSE", "std"), RMSSE_mean=("RMSSE", "mean"),
                                       WAPE_mean=("WAPE", "mean"), MAE_mean=("MAE", "mean"), RMSE_mean=("RMSE", "mean"),
                                       train_time_mean=("train_time_s", "mean"), infer_time_mean=("infer_time_s", "mean")).loc[models].reset_index()
    agg["rank_WRMSSE"] = agg["WRMSSE_mean"].rank().astype(int)
    agg.to_csv(OUT / "table_mean_over_origins.csv", index=False)
    best_per_origin = runs_df.loc[runs_df.groupby("origin")["WRMSSE"].idxmin(), ["origin_date", "model", "WRMSSE"]]
    best_per_origin.to_csv(OUT / "best_model_per_origin.csv", index=False)

    # (c) horizon buckets (all origins) ----------------------------------------
    hb = summary_table(preds, rmsse_df, ["model", "bucket"])
    # RMSSE per bucket must use the bucket's own errors
    rb = (preds.assign(se=(preds.y - preds.yhat) ** 2).groupby(["model", "origin", "sku", "bucket"], observed=True)["se"].mean().reset_index()
          .merge(scales[["origin", "sku", "scale"]], on=["origin", "sku"]))
    rb["RMSSE"] = np.sqrt(rb["se"] / rb["scale"])
    hb = hb.drop(columns="RMSSE").merge(rb.groupby(["model", "bucket"])["RMSSE"].mean().reset_index(), on=["model", "bucket"])
    hb.to_csv(OUT / "table_by_horizon_bucket.csv", index=False)
    per_h = preds.groupby(["model", "h"]).apply(lambda g: M.wape(g.y, g.yhat), include_groups=False).rename("WAPE").reset_index()
    per_h.to_csv(OUT / "wape_by_h.csv", index=False)

    # (d) demand class & volume tier --------------------------------------------
    rm = rmsse_df.merge(meta[["demand_class", "volume_tier"]], left_on="sku", right_index=True)
    by_class = rm.groupby(["model", "demand_class"])["RMSSE"].agg(["mean", "median", "count"]).reset_index()
    by_class = by_class.merge(preds.groupby(["model", "demand_class"]).apply(lambda g: M.wape(g.y, g.yhat), include_groups=False).rename("WAPE").reset_index())
    by_class.to_csv(OUT / "table_by_demand_class.csv", index=False)
    by_tier = rm.groupby(["model", "volume_tier"])["RMSSE"].agg(["mean", "median", "count"]).reset_index()
    by_tier = by_tier.merge(preds.groupby(["model", "volume_tier"]).apply(lambda g: M.wape(g.y, g.yhat), include_groups=False).rename("WAPE").reset_index())
    by_tier.to_csv(OUT / "table_by_volume_tier.csv", index=False)
    best_sku = rm[rm["origin"] == test_o].loc[lambda d: d.groupby("sku")["RMSSE"].idxmin(), "model"].value_counts(normalize=True)
    best_sku.rename("share_of_skus_best").to_csv(OUT / "share_best_per_sku_test.csv")

    # (e) statistical tests (per-SKU RMSSE) -----------------------------------
    tests = {
        "friedman_test_origin": friedman(rmsse_df, test_o),
        "friedman_all_origins": friedman(rmsse_df.assign(sku=rmsse_df["sku"] + "@" + rmsse_df["origin"].astype(str), origin=0), 0),
    }
    w_snaive = wilcoxon_vs(rmsse_df, "seasonal_naive", test_o)
    w_arima = wilcoxon_vs(rmsse_df, "arima", test_o) if "arima" in models else pd.DataFrame()
    pooled = rmsse_df.assign(sku=rmsse_df["sku"] + "@" + rmsse_df["origin"].astype(str), origin=0)
    w_arima_all = wilcoxon_vs(pooled, "arima", 0) if "arima" in models else pd.DataFrame()
    w_snaive.to_csv(OUT / "wilcoxon_vs_seasonal_naive_test.csv", index=False)
    w_arima.to_csv(OUT / "wilcoxon_vs_arima_test.csv", index=False)
    w_arima_all.to_csv(OUT / "wilcoxon_vs_arima_pooled.csv", index=False)
    (OUT / "statistical_tests.json").write_text(json.dumps(tests, indent=2))

    # (f) figures --------------------------------------------------------------
    colors = {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}
    fig, ax = plt.subplots(figsize=(9, 4))
    for m in models:
        g = per_h[per_h.model == m]
        ax.plot(g.h, g.WAPE, color=colors[m], lw=1.6, label=MODEL_INFO[m]["label"])
    ax.set_xlabel("Horizon (days ahead)"); ax.set_ylabel("WAPE"); ax.set_title("WAPE by forecast horizon (3 origins pooled)")
    ax.legend(ncol=2, fontsize=8)
    ax.text(0.01, -0.2, "Gaps = Saturdays (shop closed, WAPE undefined). Origins are Thursdays, so h = 3, 10, 17, 24 are Sundays (low volume, high relative error).",
            transform=ax.transAxes, fontsize=8, color=TEXT2)
    fig.savefig(FIG / "10_wape_by_horizon.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    t = test.sort_values("WRMSSE")
    ax.barh([MODEL_INFO[m]["label"] for m in t.model][::-1], t.WRMSSE[::-1], color=[colors[m] for m in t.model][::-1], height=0.6)
    for y, v in enumerate(t.WRMSSE[::-1]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8, color=TEXT2)
    ax.set_title(f"WRMSSE (adapted) on the test window, origin {test.origin_date.iloc[0]}"); ax.set_xlabel("WRMSSE (lower is better)")
    fig.savefig(FIG / "11_wrmsse_test.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter(agg.train_time_mean + agg.infer_time_mean, agg.WRMSSE_mean, s=60, color=[colors[m] for m in agg.model])
    for _, r in agg.iterrows():
        off = (5, -12) if r.model == "xgboost" else (5, 3)
        ax.annotate(MODEL_INFO[r.model]["label"], (r.train_time_mean + r.infer_time_mean, r.WRMSSE_mean), fontsize=8, xytext=off, textcoords="offset points", color=TEXT2)
    ax.set_xscale("symlog", linthresh=0.1); ax.set_xlabel("Fit + predict time per origin (s, symlog)"); ax.set_ylabel("Mean WRMSSE over origins")
    ax.set_title("Accuracy vs computational cost"); fig.savefig(FIG / "12_accuracy_vs_cost.png"); plt.close(fig)

    fi = extras.get("feature_importance", {}).get(f"lightgbm@{test_o}")
    if fi:
        top = pd.Series(fi).head(15)[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(top.index, top.values, color=SERIES[0], height=0.6); ax.set_title("LightGBM feature importance (split share, test origin)")
        fig.savefig(FIG / "13_lightgbm_importance.png"); plt.close(fig)
        pd.Series(fi).rename("importance").to_csv(OUT / "lightgbm_feature_importance.csv")

    tp = preds[preds.origin == test_o]
    top_skus = meta.nlargest(3, "mean_daily_sales").index
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    show = [m for m in ["seasonal_naive", "arima", "lightgbm", "lstm"] if m in models]
    for ax, s in zip(axes, top_skus):
        g = tp[tp.sku == s]
        a = g[g.model == show[0]].sort_values("date")
        ax.plot(a.date, a.y, color="#191919", lw=2, label="Actual")
        for m in show:
            gm = g[g.model == m].sort_values("date")
            ax.plot(gm.date, gm.yhat, color=colors[m], lw=1.4, label=MODEL_INFO[m]["label"])
        ax.set_title(f"{s} — {meta.loc[s, 'description'][:40]}", fontsize=10)
    import matplotlib.dates as mdates
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[0].legend(ncol=5, fontsize=8); fig.savefig(FIG / "14_example_forecasts.png"); plt.close(fig)

    # (g) markdown summary --------------------------------------------------------
    test_md = test.assign(Model=test.model.map(lambda m: MODEL_INFO[m]["label"]), Train_s=test.train_time_s, Infer_s=test.infer_time_s,
                          MAPE_pct=test.MAPE)
    bucket_order = [f"h{a}-{b}" for a, b in cfg["experiment"]["horizon_buckets"]]
    hb_piv = hb.pivot(index="model", columns="bucket", values="RMSSE").loc[models, bucket_order]
    wape_piv = hb.pivot(index="model", columns="bucket", values="WAPE").loc[models, bucket_order]
    cls_piv = by_class.pivot(index="model", columns="demand_class", values="mean").loc[models]
    tier_piv = by_tier.pivot(index="model", columns="volume_tier", values="mean").loc[models][["low", "medium", "high"]]
    md = [f"# Experiment results — run `{args.tag}`\n",
          f"Auto-generated by `scripts/evaluate.py`. {preds.sku.nunique()} SKUs, origins: "
          + ", ".join(sorted(runs_df.origin_date.unique())) + f"; horizon {cfg['experiment']['horizon']} days.\n",
          "WRMSSE is the **adapted 3-level** version (total, demand class, SKU) — not the official 12-level M5 score. "
          "MAPE is computed on points with y > 0 only (coverage column).\n",
          "## Test origin (final 28 days)\n",
          fmt_table(test_md, ["Model", "MAE", "RMSE", "MAPE_pct", "MAPE_coverage", "sMAPE", "WAPE", "RMSSE", "WRMSSE", "Train_s", "Infer_s"]),
          "\n## Mean over the 3 rolling origins\n",
          fmt_table(agg.assign(Model=agg.model.map(lambda m: MODEL_INFO[m]["label"])), ["Model", "WRMSSE_mean", "WRMSSE_std", "RMSSE_mean", "WAPE_mean", "MAE_mean", "RMSE_mean", "train_time_mean", "infer_time_mean", "rank_WRMSSE"]),
          "\n## Forecast bias (Σŷ − Σy) / Σy per origin (positive = over-forecast)\n", fmt_table(bias_piv.reset_index(), ["model", *bias_piv.columns]),
          "\n## Best model per origin (WRMSSE)\n", fmt_table(best_per_origin, ["origin_date", "model", "WRMSSE"]),
          "\n## Mean RMSSE by horizon bucket (3 origins)\n", fmt_table(hb_piv.reset_index(), ["model", *hb_piv.columns]),
          "\n## WAPE by horizon bucket (3 origins pooled)\n", fmt_table(wape_piv.reset_index(), ["model", *wape_piv.columns]),
          "\n## Mean RMSSE by demand class (3 origins)\n", fmt_table(cls_piv.reset_index(), ["model", *cls_piv.columns]),
          "\n## Mean RMSSE by volume tier (3 origins)\n", fmt_table(tier_piv.reset_index(), ["model", "low", "medium", "high"]),
          "\n## Share of SKUs where each model has the lowest RMSSE (test origin)\n",
          fmt_table(best_sku.rename("share").reset_index().rename(columns={"index": "model"}), ["model", "share"]),
          "\n## Wilcoxon signed-rank vs AutoARIMA, per-SKU RMSSE, test origin (Holm-adjusted)\n",
          fmt_table(w_arima, ["model", "median_diff", "share_better", "p_value", "p_holm", "n"], 4) if len(w_arima) else "n/a",
          "\n## Wilcoxon signed-rank vs AutoARIMA, pooled over 3 origins (Holm-adjusted)\n",
          fmt_table(w_arima_all, ["model", "median_diff", "share_better", "p_value", "p_holm", "n"], 4) if len(w_arima_all) else "n/a",
          "\n## Wilcoxon signed-rank vs Seasonal Naive, test origin (Holm-adjusted)\n",
          fmt_table(w_snaive, ["model", "median_diff", "share_better", "p_value", "p_holm", "n"], 4),
          f"\n## Friedman test (per-SKU RMSSE, test origin)\nχ² = {tests['friedman_test_origin']['statistic']:.1f}, p = {tests['friedman_test_origin']['p_value']:.2e}, "
          f"n = {tests['friedman_test_origin']['n_skus']}. Mean ranks: " + ", ".join(f"{k} {v:.2f}" for k, v in tests["friedman_test_origin"]["mean_rank"].items()) + "\n"]
    (OUT / "RESULTS.md").write_text("\n".join(md))
    summary = {"tag": args.tag, "test_origin": int(test_o), "test_origin_date": str(test.origin_date.iloc[0]), "n_skus": int(preds.sku.nunique()),
               "best_model_test_wrmsse": t.model.iloc[0], "table_test": test.to_dict(orient="records"), "table_mean": agg.to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print((OUT / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
