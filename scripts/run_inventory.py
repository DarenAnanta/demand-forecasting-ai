"""Inventory simulation experiment: baseline vs forecast-based (R, S) policies.

For evaluation origin k the forecast-error sigma of each SKU is the RMSE of the
same model at origin k−1 (strictly out-of-sample), so only origins 2..K are
simulated. All cost parameters are assumptions from configs/inventory.yaml.

Usage: python scripts/run_inventory.py [--tag main]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.forecasting.data_access import load_panel  # noqa: E402
from src.inventory.policy import InventoryParams  # noqa: E402
from src.inventory.simulation import aggregate, evaluate, forecast_order_up_to, simulate, static_order_up_to  # noqa: E402
from src.models.registry import MODEL_INFO  # noqa: E402
from src.utils.config import artifacts_dir, load_config, load_inventory_config, resolve_path  # noqa: E402
from src.utils.plotting import SERIES, TEXT2, apply_style  # noqa: E402


def sku_price(panel, o: int) -> np.ndarray:
    p = panel.P[:, max(0, o - 55): o + 1]
    with warnings.catch_warnings():  # SKUs without sales in the window -> fallback price
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(p, axis=1)
    fallback = panel.meta["median_price"].to_numpy(float)
    return np.where(np.isfinite(med), med, fallback)


def main() -> None:
    cfg, icfg = load_config(), load_inventory_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=(artifacts_dir() / "LATEST_RUN").read_text().strip())
    args = ap.parse_args()
    apply_style()
    OUT = resolve_path("experiments/results"); FIG = resolve_path(cfg["paths"]["figures_dir"])
    run_dir = artifacts_dir() / "results" / args.tag

    panel = load_panel()
    preds = pd.concat([pd.read_parquet(f) for f in run_dir.glob("predictions_*.parquet")], ignore_index=True)
    preds["model"] = preds["model"].astype(str); preds["sku"] = preds["sku"].astype(str)
    origins = sorted(preds["origin"].unique())
    models = [m for m in MODEL_INFO if m in preds["model"].unique()]
    H = cfg["experiment"]["horizon"]
    sku_pos = {s: i for i, s in enumerate(panel.sku_ids)}

    # sigma(model, sku, for_origin) = RMSE at the previous origin
    rm = preds.assign(se=(preds.y - preds.yhat) ** 2).groupby(["model", "origin", "sku"])["se"].mean().pow(0.5).rename("sigma").reset_index()
    nxt = {o: origins[i + 1] for i, o in enumerate(origins[:-1])}
    sig = rm[rm.origin.isin(nxt)].assign(for_origin=lambda d: d.origin.map(nxt)).drop(columns="origin")
    # sigma for future forecasts (beyond the data) = RMSE at the last origin
    sig_future = rm[rm.origin == origins[-1]].assign(for_origin=-1).drop(columns="origin")
    pd.concat([sig, sig_future]).to_parquet(run_dir / "sigma.parquet", index=False)

    def fc_matrix(model: str, o: int) -> np.ndarray:
        g = preds[(preds.model == model) & (preds.origin == o)]
        F = np.zeros((panel.n_skus, H))
        F[g.sku.map(sku_pos).to_numpy(), g.h.to_numpy() - 1] = g.yhat.to_numpy()
        return F

    def sigma_vec(model: str, o: int) -> np.ndarray:
        s = sig[(sig.model == model) & (sig.for_origin == o)].set_index("sku")["sigma"]
        return s.reindex(panel.sku_ids).to_numpy(float)

    rows, per_sku = [], []
    for o in origins[1:]:
        hist = panel.Y[:, : o + 1]
        actual = panel.Y[:, o + 1: o + 1 + H]
        price = sku_price(panel, o)
        mu, sd = hist[:, -28:].mean(axis=1), hist[:, -28:].std(axis=1)
        for sl in icfg["service_level_grid"]:
            params = InventoryParams.from_dict(icfg | {"service_level": sl})
            init = params.initial_cover_days * mu
            policies = {"baseline_ma28": static_order_up_to(mu, sd, H, params)}
            for m in models:
                policies[f"forecast_{m}"] = forecast_order_up_to(fc_matrix(m, o), np.nan_to_num(sigma_vec(m, o), nan=sd), params)
            for name, S in policies.items():
                kpi = evaluate(simulate(actual, S, init, params), actual, price, params)
                rows.append({"origin": int(o), "origin_date": str(panel.dates[o].date()), "service_level": sl, "policy": name, **aggregate(kpi)})
                if sl == icfg["service_level"]:
                    per_sku.append(pd.DataFrame({"origin": o, "policy": name, "sku": panel.sku_ids, **{k: v for k, v in kpi.items()}}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "inventory_all.csv", index=False)
    per_sku_df = pd.concat(per_sku, ignore_index=True)
    per_sku_df.to_parquet(run_dir / "inventory_per_sku.parquet", index=False)

    base_sl = icfg["service_level"]
    main = res[res.service_level == base_sl]
    pooled = main.groupby("policy").agg(total_cost=("total_cost", "sum"), holding_cost=("holding_cost", "sum"), ordering_cost=("ordering_cost", "sum"),
                                        stockout_cost=("stockout_cost", "sum"), lost_units=("lost_units", "sum"),
                                        fill_rate=("fill_rate", "mean"), stockout_day_rate=("stockout_day_rate_mean", "mean"),
                                        avg_inventory_value=("avg_inventory_value", "mean"), overstock_day_share=("overstock_day_share_mean", "mean"),
                                        n_orders=("n_orders", "sum")).sort_values("total_cost")
    b = pooled.loc["baseline_ma28", "total_cost"]
    pooled["cost_vs_baseline_pct"] = 100 * (pooled["total_cost"] / b - 1)
    pooled.to_csv(OUT / "inventory_summary.csv")

    # Cost at matched achieved fill rate: target service levels give different realised
    # fill rates per policy, so costs are interpolated on each policy's cost–fill curve.
    curves = res.groupby(["policy", "service_level"]).agg(cost=("total_cost", "sum"), fill=("fill_rate", "mean")).reset_index()
    lo = curves.groupby("policy")["fill"].min().max()
    hi = curves.groupby("policy")["fill"].max().min()
    grid = np.round(np.linspace(lo, hi, 4), 4) if hi > lo else np.array([])
    matched = {}
    for pol, g in curves.groupby("policy"):
        g = g.sort_values("fill")
        matched[pol] = np.interp(grid, g["fill"], g["cost"]) if len(grid) else []
    matched = pd.DataFrame(matched, index=[f"fill_{f:.3f}" for f in grid]).T
    if len(grid):
        matched["mean_vs_baseline_pct"] = 100 * (matched.mean(axis=1) / matched.loc["baseline_ma28"].mean() - 1)
        matched = matched.sort_values("mean_vs_baseline_pct")
    matched.to_csv(OUT / "inventory_cost_at_matched_fill.csv")

    # Paired per-SKU test: total cost of each forecast policy vs baseline (pooled origins)
    piv = per_sku_df.assign(key=per_sku_df.sku + "@" + per_sku_df.origin.astype(str)).pivot(index="key", columns="policy", values="total_cost")
    tests = []
    for p in piv.columns:
        if p == "baseline_ma28":
            continue
        d = piv[p] - piv["baseline_ma28"]
        w = stats.wilcoxon(piv[p], piv["baseline_ma28"])
        tests.append({"policy": p, "median_diff_cost": float(d.median()), "share_cheaper": float((d < 0).mean()), "p_value": float(w.pvalue)})
    tests = pd.DataFrame(tests).sort_values("p_value").reset_index(drop=True)
    k = len(tests)
    tests["p_holm"] = np.minimum(1, np.maximum.accumulate(tests["p_value"].to_numpy() * (k - np.arange(k))))
    tests.to_csv(OUT / "inventory_wilcoxon_vs_baseline.csv", index=False)

    # RQ4: does forecast accuracy translate into lower inventory cost?
    acc = pd.read_csv(OUT / "runs_all_origins.csv")
    acc = acc[acc.origin.isin(origins[1:])].groupby("model")["WRMSSE"].mean()
    cost = pooled.drop(index="baseline_ma28")["total_cost"].rename(lambda p: p.removeprefix("forecast_"))
    j = pd.concat([acc, cost], axis=1).dropna()
    rho = stats.spearmanr(j["WRMSSE"], j["total_cost"])
    fill = pooled.drop(index="baseline_ma28")["fill_rate"].rename(lambda p: p.removeprefix("forecast_"))
    rho_fill = stats.spearmanr(j["WRMSSE"], fill.reindex(j.index))
    summary = {"tag": args.tag, "service_level": base_sl, "origins_simulated": [str(panel.dates[o].date()) for o in origins[1:]],
               "assumptions": icfg, "pooled": pooled.reset_index().to_dict(orient="records"),
               "spearman_wrmsse_vs_total_cost": {"rho": float(rho.statistic), "p": float(rho.pvalue), "n_models": int(len(j))},
               "spearman_wrmsse_vs_fill_rate": {"rho": float(rho_fill.statistic), "p": float(rho_fill.pvalue)},
               "wilcoxon_vs_baseline": tests.to_dict(orient="records"),
               "cost_at_matched_fill": matched.reset_index().rename(columns={"index": "policy"}).to_dict(orient="records"),
               "matched_fill_grid": grid.tolist()}
    (OUT / "inventory_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Figures ------------------------------------------------------------------
    order = list(pooled.index)
    lbl = lambda p: "Baseline (MA28 static)" if p == "baseline_ma28" else MODEL_INFO[p.removeprefix("forecast_")]["label"]  # noqa: E731
    fig, ax = plt.subplots(figsize=(9, 4.5))
    left = np.zeros(len(order))
    for i, comp in enumerate(["holding_cost", "ordering_cost", "stockout_cost"]):
        v = pooled.loc[order, comp].to_numpy()
        ax.barh([lbl(p) for p in order], v, left=left, color=SERIES[i], height=0.6, label=comp.replace("_", " "), edgecolor="white", linewidth=1)
        left += v
    ax.invert_yaxis(); ax.set_xlabel("Simulated cost, GBP (assumed parameters), 2 windows pooled")
    ax.set_title(f"Inventory cost by policy (service level {base_sl:.0%})"); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.savefig(FIG / "15_inventory_cost.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    pol_show = ["baseline_ma28"] + [f"forecast_{m}" for m in ["seasonal_naive", "arima", "random_forest", "lightgbm", "lstm"] if m in models]
    for i, p in enumerate(pol_show):
        g = res[res.policy == p].groupby("service_level").agg(c=("total_cost", "sum"), f=("fill_rate", "mean")).reset_index()
        ax.plot(g.f, g.c, marker="o", color=SERIES[i], label=lbl(p), lw=1.6, ms=5)
    ax.set_xlabel("Fill rate (units served / demand)"); ax.set_ylabel("Total simulated cost (GBP)")
    ax.set_title("Cost–service trade-off across target service levels"); ax.legend(fontsize=8)
    ax.text(0.01, 0.02, "Points: target SL " + ", ".join(f"{s:.0%}" for s in icfg["service_level_grid"]), transform=ax.transAxes, fontsize=8, color=TEXT2)
    fig.savefig(FIG / "16_inventory_tradeoff.png"); plt.close(fig)
    print(pooled.round(3).to_string()); print(tests.to_string()); print(json.dumps(summary["spearman_wrmsse_vs_total_cost"]))


if __name__ == "__main__":
    main()
