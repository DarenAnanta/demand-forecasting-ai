"""Inventory simulation experiment (v2): does better forecasting reduce inventory cost?

Policies (periodic review R, lead time L, order-up-to S_t; lost sales):

* ``baseline_ma28``         - no forecast model: S = mean of the last 28 days x (R+L)
                               + normal fill-rate safety stock from the 28-day SD.
* ``<model>|normal``        - S_t = model forecast over [t, t+R+L) + normal fill-rate SS
                               with sigma = the model's daily RMSE in earlier windows.
* ``<model>|empirical``     - same forecast, distribution-free fill-rate SS from the
                               model's (R+L)-day cumulative errors in earlier windows.

Leakage control: at test origin o only backtest windows that END at or before o
are used for the error statistics (the validation origins provide them for the
first test origin). All three test windows are simulated.

Cost parameters are ASSUMPTIONS (configs/inventory.yaml); the dataset has no
inventory, cost or lead-time data. Results are reported as relative
comparisons and checked for robustness to the cost and lead-time assumptions.

Usage: python scripts/run_inventory.py [--tag v2]
"""
import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.evaluation.stats import holm  # noqa: E402
from src.forecasting.data_access import load_panel  # noqa: E402
from src.inventory.policy import InventoryParams, cumulative_errors, empirical_fill_rate_ss, normal_fill_rate_ss  # noqa: E402
from src.inventory.simulation import aggregate, evaluate, forecast_order_up_to, simulate, static_order_up_to  # noqa: E402
from src.models.registry import MAIN_MODELS, model_label  # noqa: E402
from src.utils.config import artifacts_dir, load_config, load_inventory_config, resolve_path  # noqa: E402
from src.utils.plotting import SERIES, TEXT2, apply_style  # noqa: E402

BASE = "baseline_ma28"


def sku_price(panel, o: int) -> np.ndarray:
    """Median observed price in the 8 weeks up to the origin (fallback: overall median)."""
    p = panel.P[:, max(0, o - 55): o + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(p, axis=1)
    return np.where(np.isfinite(med), med, panel.meta["median_price"].to_numpy(float))


def policy_label(p: str) -> str:
    if p == BASE:
        return "Baseline (MA-28, no model)"
    m, ss = p.split("|")
    return f"{model_label(m)} + {ss} SS"


def main() -> None:
    cfg, icfg = load_config(), load_inventory_config()
    latest = artifacts_dir() / "LATEST_RUN"
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=latest.read_text().strip() if latest.exists() else "v2")
    args = ap.parse_args()
    apply_style()
    OUT, FIG = resolve_path("experiments/results"), resolve_path(cfg["paths"]["figures_dir"])
    run_dir = artifacts_dir() / "results" / args.tag
    rcfg = json.loads((run_dir / "config.json").read_text())
    test_o = [int(o) for o in rcfg["split"]["test"]]
    all_o = sorted(int(o) for o in rcfg["split"]["validation"] + rcfg["split"]["test"])
    H = cfg["experiment"]["horizon"]

    panel = load_panel()
    preds = pd.concat([pd.read_parquet(f) for f in run_dir.glob("predictions_*.parquet")], ignore_index=True)
    preds["model"] = preds["model"].astype(str)
    preds["sku"] = preds["sku"].astype(str)
    in_run = set(preds["sku"].unique())
    if len(in_run) < panel.n_skus:  # development runs on a SKU subset
        panel = panel.select([s for s in panel.sku_ids if s in in_run])
    models = [m for m in MAIN_MODELS if m in preds["model"].unique()]
    sku_pos = {s: i for i, s in enumerate(panel.sku_ids)}
    F = {}
    for (m, o), g in preds[preds.model.isin(models)].groupby(["model", "origin"]):
        X = np.full((panel.n_skus, H), np.nan)
        X[g.sku.map(sku_pos).to_numpy(), g.h.to_numpy() - 1] = g.yhat.to_numpy()
        F[(m, int(o))] = X
    actual = {o: panel.Y[:, o + 1: o + 1 + H].astype(float) for o in all_o}

    def past(o: int) -> list[int]:  # windows fully observed at origin o
        return [p for p in all_o if p + H <= o and all((m, p) in F for m in models)]

    def build_policies(o: int, params: InventoryParams, model_list: list[str]) -> dict[str, np.ndarray]:
        P, R, beta = params.protection_days, params.review_period_days, params.service_level
        hist = panel.Y[:, : o + 1].astype(float)
        mu, sd = hist[:, -28:].mean(1), hist[:, -28:].std(1)
        pol = {BASE: static_order_up_to(mu, normal_fill_rate_ss(sd * np.sqrt(P), mu * R, beta), H, params)}
        prev = past(o)
        for m in model_list:
            f = F[(m, o)]
            cyc = np.nanmean(f, axis=1) * R
            err_d = np.concatenate([actual[p] - F[(m, p)] for p in prev], axis=1)
            sig = np.sqrt(np.nanmean(err_d ** 2, axis=1))
            cum = np.concatenate([cumulative_errors(actual[p], F[(m, p)], P) for p in prev], axis=1)
            pol[f"{m}|normal"] = forecast_order_up_to(f, normal_fill_rate_ss(sig * np.sqrt(P), cyc, beta), params)
            pol[f"{m}|empirical"] = forecast_order_up_to(f, empirical_fill_rate_ss(cum, cyc, beta), params)
        return pol

    def run(params: InventoryParams, model_list: list[str], keep_sku: bool = False):
        rows, per_sku = [], []
        for o in test_o:
            price = sku_price(panel, o)
            init = params.initial_cover_days * panel.Y[:, o - 27: o + 1].mean(1)
            for name, S in build_policies(o, params, model_list).items():
                sim = simulate(actual[o], S, init, params)
                kpi = evaluate(sim, actual[o], price, params)
                # diagnostic: lost units on days whose single-day demand exceeds the order-up-to level of the
                # last review (no reasonable safety stock can serve them: wholesale spikes)
                last_review = (np.arange(H) // params.review_period_days) * params.review_period_days
                oversize = actual[o] > S[:, last_review]
                rows.append({"origin": o, "origin_date": str(panel.dates[o].date()), "policy": name, **aggregate(kpi),
                             "lost_units_oversize_days": float(sim.lost[oversize].sum()),
                             "demand_units": float(actual[o].sum())})
                if keep_sku:
                    per_sku.append(pd.DataFrame({"origin": o, "policy": name, "sku": panel.sku_ids, **kpi}))
        return pd.DataFrame(rows), (pd.concat(per_sku, ignore_index=True) if keep_sku else None)

    def pool(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("policy")
        out = g[["total_cost", "holding_cost", "ordering_cost", "stockout_cost", "lost_units", "n_orders"]].sum()
        out["avg_inventory_value"] = g["avg_inventory_value"].mean()
        out["stockout_day_rate"] = g["stockout_day_rate_mean"].mean()
        out["overstock_day_share"] = g["overstock_day_share_mean"].mean()
        return out

    # demand totals per test window (for the unit-weighted pooled fill rate)
    demand_total = {o: actual[o].sum() for o in test_o}

    def pooled_table(df: pd.DataFrame) -> pd.DataFrame:
        t = pool(df)
        lost = df.groupby("policy")["lost_units"].sum()
        t["fill_rate"] = 1 - lost / sum(demand_total.values())
        t["cost_vs_baseline_pct"] = 100 * (t.total_cost / t.loc[BASE, "total_cost"] - 1)
        return t.sort_values("total_cost")

    base_params = InventoryParams.from_dict(icfg)
    res_main, per_sku = run(base_params, models, keep_sku=True)
    res_main.to_csv(OUT / "inventory_by_window.csv", index=False)
    per_sku.to_parquet(run_dir / "inventory_per_sku.parquet", index=False)
    pooled = pooled_table(res_main)
    g = res_main.groupby("policy")
    pooled["lost_share_oversize_days"] = g["lost_units_oversize_days"].sum() / g["lost_units"].sum()
    pooled["fill_rate_excl_oversize_days"] = 1 - (g["lost_units"].sum() - g["lost_units_oversize_days"].sum()) / sum(demand_total.values())
    pooled.to_csv(OUT / "inventory_summary.csv")
    fill_by_window = res_main.assign(fill_rate=1 - res_main.lost_units / res_main.demand_units).pivot(
        index="policy", columns="origin_date", values="fill_rate")
    fill_by_window.to_csv(OUT / "inventory_fill_by_window.csv")

    # ---- service-level grid -> cost-fill curves and cost at matched achieved fill rate ------
    grid_rows = []
    for sl in icfg["service_level_grid"]:
        r, _ = run(InventoryParams.from_dict(icfg | {"service_level": sl}), models)
        t = pooled_table(r)
        grid_rows += [{"service_level": sl, "policy": p, "total_cost": v.total_cost, "fill_rate": v.fill_rate} for p, v in t.iterrows()]
    curves = pd.DataFrame(grid_rows)
    curves.to_csv(OUT / "inventory_service_level_grid.csv", index=False)
    lo, hi = curves.groupby("policy")["fill_rate"].min().max(), curves.groupby("policy")["fill_rate"].max().min()
    fill_grid = np.round(np.linspace(lo, hi, 4), 4) if hi > lo else np.array([])
    matched = {}
    for pol, g in curves.groupby("policy"):
        g = g.sort_values("fill_rate")
        matched[pol] = np.interp(fill_grid, g.fill_rate, g.total_cost) if len(fill_grid) else []
    matched = pd.DataFrame(matched, index=[f"fill_{f:.3f}" for f in fill_grid]).T
    if len(fill_grid):
        matched["mean_vs_baseline_pct"] = 100 * (matched.mean(axis=1) / matched.loc[BASE].mean() - 1)
        matched = matched.sort_values("mean_vs_baseline_pct")
    matched.to_csv(OUT / "inventory_cost_at_matched_fill.csv")

    # ---- paired per-SKU test vs baseline (SKU-windows), Holm ----------------------------------
    piv = per_sku.assign(key=per_sku.sku + "@" + per_sku.origin.astype(str)).pivot(index="key", columns="policy", values="total_cost")
    tests = []
    for p in piv.columns.drop(BASE):
        d = piv[p] - piv[BASE]
        tests.append({"policy": p, "mean_diff_cost": float(d.mean()), "median_diff_cost": float(d.median()),
                      "share_cheaper": float((d < 0).mean()), "p_value": float(stats.wilcoxon(piv[p], piv[BASE]).pvalue)})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_value)
    tests = tests.sort_values("mean_diff_cost").reset_index(drop=True)
    tests.to_csv(OUT / "inventory_wilcoxon_vs_baseline.csv", index=False)

    # ---- sensitivity: lead time, and cost-parameter multipliers -------------------------------
    lt_rows = []
    for L in icfg.get("lead_time_grid", [1, 3, 7]):
        t = pooled_table(run(InventoryParams.from_dict(icfg | {"lead_time_days": L}), models)[0])
        lt_rows += [{"lead_time_days": L, "policy": p, "total_cost": v.total_cost, "fill_rate": v.fill_rate,
                     "cost_vs_baseline_pct": v.cost_vs_baseline_pct} for p, v in t.iterrows()]
    lead_sens = pd.DataFrame(lt_rows)
    lead_sens.to_csv(OUT / "inventory_sensitivity_lead_time.csv", index=False)
    # Costs are linear in the cost parameters for a fixed simulated path, so alternative
    # cost assumptions are evaluated exactly by rescaling the cost components.
    mults = icfg.get("cost_multiplier_grid", [0.5, 1.0, 2.0])
    comp = pooled[["holding_cost", "ordering_cost", "stockout_cost"]]
    cs_rows = []
    for a, b, c in itertools.product(mults, repeat=3):
        tot = comp.holding_cost * a + comp.ordering_cost * b + comp.stockout_cost * c
        cs_rows.append({"holding_x": a, "ordering_x": b, "stockout_x": c, "cheapest": tot.idxmin(),
                        **{f"{p}": float(v) for p, v in tot.items()}})
    cost_sens = pd.DataFrame(cs_rows)
    cost_sens.to_csv(OUT / "inventory_sensitivity_costs.csv", index=False)
    pol_cols = list(pooled.index)
    beats_base = {p: float((cost_sens[p] < cost_sens[BASE]).mean()) for p in pol_cols if p != BASE}

    # ---- RQ: does forecast accuracy translate into inventory performance? ----------------------
    acc = pd.read_csv(OUT / "table_main_test.csv").set_index("model")["WRMSSE"] if (OUT / "table_main_test.csv").exists() else None
    corr = {}
    if acc is not None:
        for ss in ("normal", "empirical"):
            sub = pooled.loc[[f"{m}|{ss}" for m in models]]
            j = pd.DataFrame({"WRMSSE": acc.reindex(models).to_numpy(), "cost": sub.total_cost.to_numpy(),
                              "fill": sub.fill_rate.to_numpy()}, index=models).dropna()
            mc = matched.loc[[f"{m}|{ss}" for m in j.index], "mean_vs_baseline_pct"].to_numpy() if len(fill_grid) else None
            corr[ss] = {"n_models": int(len(j)),
                        "spearman_wrmsse_vs_cost": stats.spearmanr(j.WRMSSE, j.cost).statistic,
                        "spearman_wrmsse_vs_fill": stats.spearmanr(j.WRMSSE, j.fill).statistic,
                        "spearman_wrmsse_vs_matched_fill_cost": stats.spearmanr(j.WRMSSE, mc).statistic if mc is not None else None}

    summary = {"tag": args.tag, "service_level_target_fill_rate": base_params.service_level,
               "test_windows": [str(panel.dates[o].date()) for o in test_o],
               "error_history_windows": {str(panel.dates[o].date()): [str(panel.dates[p].date()) for p in past(o)] for o in test_o},
               "assumptions": icfg, "pooled": pooled.reset_index().to_dict(orient="records"),
               "fill_rate_by_window": fill_by_window.reset_index().to_dict(orient="records"),
               "matched_fill_grid": fill_grid.tolist(),
               "cost_at_matched_fill": matched.reset_index().rename(columns={"index": "policy"}).to_dict(orient="records"),
               "wilcoxon_vs_baseline": tests.to_dict(orient="records"),
               "share_of_cost_scenarios_cheaper_than_baseline": beats_base,
               "cheapest_policy_count_over_cost_scenarios": cost_sens.cheapest.value_counts().to_dict(),
               "accuracy_vs_inventory_spearman": corr}
    (OUT / "inventory_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---- figures -----------------------------------------------------------------------------
    colors = {m: SERIES[i % len(SERIES)] for i, m in enumerate(MAIN_MODELS)}
    order = list(pooled.index)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    left = np.zeros(len(order))
    for i, comp_name in enumerate(["holding_cost", "ordering_cost", "stockout_cost"]):
        v = pooled.loc[order, comp_name].to_numpy()
        ax.barh([policy_label(p) for p in order], v, left=left, color=SERIES[i], height=0.65,
                label=comp_name.replace("_", " "), edgecolor="white", linewidth=1)
        left += v
    for y, (tot, fr) in enumerate(zip(pooled.loc[order, "total_cost"], pooled.loc[order, "fill_rate"])):
        ax.text(tot, y, f"  fill {fr:.1%}", va="center", fontsize=7.5, color=TEXT2)
    ax.invert_yaxis(); ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Simulated cost, GBP (ASSUMED cost parameters), 3 test windows pooled")
    ax.set_title(f"Inventory cost by policy (target fill rate {base_params.service_level:.0%})")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.savefig(FIG / "15_inventory_cost.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, ss in zip(axes, ["normal", "empirical"]):
        g = curves[curves.policy == BASE].sort_values("fill_rate")
        ax.plot(g.fill_rate, g.total_cost, color="#191919", marker="o", ms=5, lw=1.8, label=policy_label(BASE))
        for m in models:
            g = curves[curves.policy == f"{m}|{ss}"].sort_values("fill_rate")
            ax.plot(g.fill_rate, g.total_cost, color=colors[m], marker="o", ms=4, lw=1.4, label=model_label(m))
        ax.set_title(f"Forecast + {ss} safety stock"); ax.set_xlabel("Achieved fill rate")
    axes[0].set_ylabel("Total simulated cost (GBP, assumed parameters)")
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Cost-service trade-off (target fill rate " + ", ".join(f"{s:.0%}" for s in icfg["service_level_grid"]) + ")")
    fig.savefig(FIG / "16_inventory_tradeoff.png"); plt.close(fig)

    print(pooled.round(3).to_string())
    print(matched.round(1).to_string())
    print(tests.round(4).to_string())
    print(json.dumps({"beats_baseline_share": beats_base, "corr": corr}, indent=1, default=float))


if __name__ == "__main__":
    main()
