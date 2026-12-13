import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard, post
from app.frontend.ui import LABELS, MODEL_COLOR, SERIES, default_index, layout, policy_label

# Every simulation parameter with its meaning; values come from the API (configs/inventory.yaml).
ASSUMPTION_ROWS = [
    ("lead_time_days", "Lead time L (days)", "Days between placing and receiving an order"),
    ("review_period_days", "Review period R (days)", "An order is placed every R days (periodic review)"),
    ("service_level", "Target fill rate", "Share of demand units that should be served from stock"),
    ("unit_cost_ratio", "Unit cost (× price)", "Purchase cost per unit as a share of the observed selling price"),
    ("holding_cost_rate_annual", "Holding cost (× unit cost / year)", "Charged daily on end-of-day stock"),
    ("ordering_cost", "Ordering cost (£ / order)", "Fixed cost per purchase order per SKU"),
    ("stockout_penalty_ratio", "Stockout penalty (× price / lost unit)", "Unmet demand is lost (no backorders)"),
    ("initial_cover_days", "Initial stock (days of cover)", "Starting stock = this many days of mean recent demand"),
    ("overstock_cover_days", "Overstock threshold (days of cover)", "Stock above this many days of demand is flagged"),
    ("service_level_grid", "Target fill-rate grid", "Targets used for the cost vs fill-rate curve"),
    ("lead_time_grid", "Lead-time sensitivity (days)", "Lead times re-simulated for robustness"),
    ("cost_multiplier_grid", "Cost multipliers", "Holding × ordering × stockout cost scaled by these factors (27 scenarios)"),
]


def assumptions_table(a: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Parameter": label, "Value": str(a[k]), "Meaning": meaning} for k, label, meaning in ASSUMPTION_ROWS if k in a])


def simulation_rules() -> None:
    st.markdown(
        "- **Policy:** periodic review (R, S) with lost sales. Each day: receive orders due today → on a review day order "
        "S − inventory position → serve demand from stock (unmet demand is lost) → charge holding cost on the remaining stock.\n"
        "- **Model policies:** S = model forecast over the next R + L days + safety stock. *normal* SS uses the model's daily "
        "RMSE; *empirical* SS uses the model's (R + L)-day cumulative errors. Both use only backtest windows that ended "
        "on or before the origin (no look-ahead).\n"
        "- **Baseline (no model):** constant S = mean of the last 28 days × (R + L) + normal safety stock from the 28-day SD.\n"
        "- **Costs** = holding + ordering + stockout penalty, all from the assumed ratios above. They allow a *relative* "
        "comparison of policies only.\n"
        "- **Reorder point** is shown as a continuous-review reference (μ·L + z·σ·√L); the simulated policy orders up to S.")


@guard
def page():
    st.title("Inventory Optimization")
    st.warning("The dataset contains no inventory, cost or lead-time data. All parameters below are **experimental assumptions** "
               "(defaults from configs/inventory.yaml) and results are simulations, not the retailer's real costs.")
    with st.expander("Simulation assumptions and rules (configs/inventory.yaml)"):
        st.dataframe(assumptions_table(get("/inventory/summary")["assumptions"]), hide_index=True, width="stretch")
        simulation_rules()
    tab1, tab2, tab3 = st.tabs(["Single SKU", "Portfolio risk", "Policy comparison"])
    all_models = get("/models")
    rec_model = get("/overview").get("recommended_model")  # pre-registered rule (Model Evaluation page)
    with tab1:
        prods = pd.DataFrame(get("/products"))
        DESC = dict(zip(prods.sku, prods.description))
        c = st.columns([2, 1, 1, 1])
        sku = c[0].selectbox("Product", prods.sku, format_func=lambda s: f"{s} — {DESC.get(s, '')}", key="inv_sku")
        mode = c[3].radio("Mode", ["backtest", "future"], key="inv_mode",
                          help="backtest also simulates the baseline and the forecast policy against the actual demand of the last test window")
        models = [m["name"] for m in all_models if m["available" if mode == "backtest" else "available_future"]]
        model = c[1].selectbox("Forecast model", models, index=default_index(models, rec_model), format_func=lambda m: LABELS[m], key="inv_model")
        ss_method = c[2].radio("Safety stock", ["empirical", "normal"], key="inv_ss",
                               help="empirical: from the model's past cumulative forecast errors (distribution-free); normal: normal approximation")
        with st.expander("Assumptions (all editable)", expanded=True):
            p = st.columns(4)
            lt = p[0].number_input("Lead time (days)", 0, 14, 3)
            rp = p[1].number_input("Review period (days)", 1, 14, 7)
            sl = p[2].slider("Target fill rate", 0.80, 0.995, 0.95, 0.005)
            init = p[3].number_input("Current inventory (units, blank = 7 days cover)", min_value=0.0, value=None, placeholder="auto")
            q = st.columns(4)
            hc = q[0].number_input("Holding cost (% of unit cost / year)", 0.0, 200.0, 25.0) / 100
            oc = q[1].number_input("Ordering cost (£ / order)", 0.0, 1000.0, 15.0)
            sp = q[2].number_input("Stockout penalty (% of price / unit)", 0.0, 500.0, 50.0) / 100
            uc = q[3].number_input("Unit cost (% of price)", 0.0, 100.0, 60.0) / 100
        r = post("/inventory/optimize", {"sku": sku, "model": model, "mode": mode, "ss_method": ss_method,
                                          "lead_time_days": lt, "review_period_days": rp, "service_level": sl,
                                          "holding_cost_rate_annual": hc, "ordering_cost": oc, "stockout_penalty_ratio": sp, "unit_cost_ratio": uc,
                                          "current_inventory": init})
        rec = r["recommendation"]
        k = st.columns(6)
        k[0].metric("Forecast demand (28d)", f"{rec['forecast_total']:,.0f}")
        k[1].metric("Safety stock", f"{rec['safety_stock']:,.0f}",
                    help=f"Fill-rate safety stock over R+L days ({rec['ss_method']}); normal = {rec['safety_stock_normal']:,.1f}, "
                         f"empirical = {rec['safety_stock_empirical'] if rec['safety_stock_empirical'] is not None else '–'}")
        k[2].metric("Reorder point (L)", f"{rec['reorder_point']:,.0f}", help="continuous-review reference: μ·L + z·σ·√L")
        k[3].metric("Order-up-to level", f"{rec['order_up_to_level']:,.0f}")
        k[4].metric("Recommended order now", f"{rec['recommended_order_qty']:,.0f}")
        k[5].metric("EOQ (reference)", f"{rec['eoq']:,.0f}")
        k = st.columns(4)
        k[0].metric("Current inventory", f"{rec['current_inventory']:,.0f}")
        k[1].metric("Stockout risk in lead time", f"{rec['stockout_risk_lead_time']:.0%}")
        k[2].metric("Days of cover", f"{rec['days_of_cover']:.1f}" if rec["days_of_cover"] is not None else "∞")
        k[3].metric("Overstock flag", "YES" if rec["overstock_flag"] else "no")
        st.caption(f"Daily forecast-error RMSE = {rec['sigma_forecast_daily']:.2f} — {rec['error_source']} "
                   f"({rec['n_error_samples']} cumulative-error samples).")
        fig = go.Figure()
        if r["actual"]:
            fig.add_bar(x=r["dates"], y=r["actual"], name="Actual demand", marker_color="rgba(25,25,25,0.25)")
        fig.add_scatter(x=r["dates"], y=r["forecast"], name="Forecast", line=dict(color=MODEL_COLOR[model], width=2))
        fig.add_scatter(x=r["dates"], y=rec["projected_stock_no_order"], name="Projected stock (no new order)", line=dict(color=SERIES[7], width=1.5, dash="dot"))
        fig.add_hline(y=rec["reorder_point"], line_dash="dash", line_color=SERIES[3], annotation_text="ROP")
        st.plotly_chart(layout(fig, "Forecast demand and projected stock", 360, "Units"), width="stretch")
        st.caption("Projected stock = current inventory minus cumulative forecast, without any new order; values below zero "
                   "show the expected shortfall if nothing is ordered. The inputs above change only this Single SKU view.")
        if rec.get("simulation"):
            st.subheader("Simulation on actual demand (last test window)")
            sim = rec["simulation"]
            fig = go.Figure()
            for i, (name, s) in enumerate(sim.items()):
                fig.add_scatter(x=r["dates"], y=s["on_hand"], name=f"On hand — {name}", line=dict(color=["#191919", MODEL_COLOR[model]][i], width=2))
            fig.add_bar(x=r["dates"], y=r["actual"], name="Demand", marker_color="rgba(25,25,25,0.2)")
            st.plotly_chart(layout(fig, None, 340, "Units"), width="stretch")
            kp = pd.DataFrame({n: s["kpi"] for n, s in sim.items()}).T
            st.dataframe(kp[["total_cost", "holding_cost", "ordering_cost", "stockout_cost", "fill_rate", "lost_units", "avg_on_hand_units", "n_orders"]]
                         .style.format({"total_cost": "£{:,.2f}", "holding_cost": "£{:,.2f}", "ordering_cost": "£{:,.2f}", "stockout_cost": "£{:,.2f}",
                                        "fill_rate": "{:.1%}", "lost_units": "{:,.0f}", "avg_on_hand_units": "{:,.1f}", "n_orders": "{:.0f}"}), width="stretch")
    with tab2:
        c = st.columns(4)
        mode2 = c[1].radio("Mode", ["future", "backtest"], key="risk_mode")
        models2 = [m["name"] for m in all_models if m["available" if mode2 == "backtest" else "available_future"]]
        m2 = c[0].selectbox("Model", models2, index=default_index(models2, rec_model), format_func=lambda m: LABELS[m], key="risk_model")
        ss2 = c[2].radio("Safety stock", ["empirical", "normal"], key="risk_ss")
        sort = c[3].selectbox("Sort by", ["stockout_risk_lead_time", "days_of_cover", "recommended_order_value", "forecast_total"])
        with st.spinner("Computing the policy for every SKU…"):
            rk = get("/inventory/risk", model=m2, mode=mode2, ss_method=ss2, sort_by=sort, limit=2000)
        s = rk["summary"]
        k = st.columns(4)
        k[0].metric("SKUs", s["n_skus"]); k[1].metric("High stockout risk (>50%)", s["high_stockout_risk_skus"])
        k[2].metric("Overstocked", s["overstock_skus"]); k[3].metric("Recommended order value (at cost)", f"£{s['total_recommended_order_value']:,.0f}")
        st.caption(rk["note"])
        df = pd.DataFrame(rk["rows"])
        st.dataframe(df.style.format({"price": "£{:.2f}", "forecast_total": "{:,.0f}", "current_inventory": "{:,.0f}",
                                      "safety_stock": "{:,.0f}", "reorder_point": "{:,.0f}",
                                      "order_up_to_level": "{:,.0f}", "recommended_order_qty": "{:,.0f}", "recommended_order_value": "£{:,.0f}",
                                      "stockout_risk_lead_time": "{:.0%}", "days_of_cover": "{:.1f}"}), hide_index=True, width="stretch", height=480)
    with tab3:
        inv = get("/inventory/summary")
        summ = inv["summary"]
        if not summ:
            st.warning("Run scripts/run_inventory.py first."); return
        st.info("These results were pre-computed by scripts/run_inventory.py with the default assumptions (table in "
                "*Simulation assumptions and rules* above), for all 1,092 SKUs over the 3 test windows. "
                "Editing the inputs in the Single SKU tab does not change them.")
        st.write(f"Simulated test windows: {', '.join(summ['test_windows'])}; target fill rate {summ['service_level_target_fill_rate']:.0%}. "
                 "Safety stocks use only forecast errors from windows that ended before each origin. " + inv["note"])
        pooled = pd.DataFrame(inv["pooled"])
        pooled.insert(0, "Policy", pooled.policy.map(policy_label))
        st.dataframe(pooled.drop(columns="policy").style.format(
            {c: "£{:,.0f}" for c in ["total_cost", "holding_cost", "ordering_cost", "stockout_cost", "avg_inventory_value"]}
            | {"fill_rate": "{:.1%}", "stockout_day_rate": "{:.1%}", "overstock_day_share": "{:.1%}", "cost_vs_baseline_pct": "{:+.1f}%",
               "lost_units": "{:,.0f}", "n_orders": "{:,.0f}"}), hide_index=True, width="stretch", height=420)
        grid = pd.DataFrame(inv["service_level_grid"])
        ss_pick = st.radio("Safety-stock method in the chart", ["empirical", "normal"], horizontal=True, key="tradeoff_ss")
        fig = go.Figure()
        for pol in ["baseline_ma28"] + [p for p in grid.policy.unique() if p.endswith("|" + ss_pick)]:
            gg = grid[grid.policy == pol].sort_values("fill_rate")
            m = pol.split("|")[0]
            color = "#191919" if pol == "baseline_ma28" else MODEL_COLOR.get(m, SERIES[0])
            fig.add_scatter(x=gg.fill_rate, y=gg.total_cost, mode="lines+markers", name=policy_label(pol), line=dict(color=color, width=2),
                            marker=dict(size=8), text=gg.service_level,
                            hovertemplate="target %{text:.0%}: fill %{x:.1%}, cost £%{y:,.0f}<extra>" + policy_label(pol) + "</extra>")
        st.plotly_chart(layout(fig, "Cost vs achieved fill rate across target fill rates", 420, "Total cost (£, assumed)")
                        .update_layout(hovermode="closest").update_xaxes(title="Achieved fill rate", tickformat=".0%"), width="stretch")
        cm = pd.DataFrame(inv["cost_at_matched_fill"])
        if len(cm):
            cm = cm.rename(columns={cm.columns[0]: "policy"})
            cm.insert(0, "Policy", cm.policy.map(policy_label))
            st.write("**Total cost at matched achieved fill rate** (interpolated on each policy's curve — the fair comparison, "
                     "because a target yields different realised fill rates per policy):")
            st.dataframe(cm.drop(columns="policy").style.format({c: "£{:,.0f}" for c in cm.columns if c.startswith("fill_")}
                                                                 | {"mean_vs_baseline_pct": "{:+.2f}%"}), hide_index=True, width="stretch")
        lt = pd.DataFrame(inv["lead_time_sensitivity"])
        if len(lt):
            st.write("**Lead-time sensitivity** (cost relative to the baseline at the same lead time):")
            st.dataframe(lt.pivot(index="policy", columns="lead_time_days", values="cost_vs_baseline_pct").rename(index=policy_label)
                         .rename(columns=lambda c: f"L = {c} d").style.format("{:+.1f}%"), width="stretch")
        share = summ.get("share_of_cost_scenarios_cheaper_than_baseline") or {}
        if share:
            st.write("**Cost-assumption sensitivity:** share of 27 scenarios (holding, ordering, stockout cost × 0.5/1/2) in which the policy "
                     "is cheaper than the baseline:")
            st.dataframe(pd.Series(share, name="share").rename(index=policy_label).sort_values(ascending=False).to_frame().style.format("{:.0%}"),
                         width="stretch")
        st.write("Paired Wilcoxon test of per-SKU total cost vs baseline (SKU × window, Holm-adjusted):")
        w = pd.DataFrame(inv["wilcoxon"])
        if len(w):
            w.insert(0, "Policy", w.policy.map(policy_label))
            st.dataframe(w.drop(columns="policy").style.format({"mean_diff_cost": "{:+.2f}", "median_diff_cost": "{:+.2f}", "share_cheaper": "{:.0%}",
                                                                "p_value": "{:.2e}", "p_holm": "{:.2e}"}), hide_index=True, width="stretch")
        corr = summ.get("accuracy_vs_inventory_spearman") or {}
        for ss, c_ in corr.items():
            st.write(f"Spearman ρ between model WRMSSE and simulated outcome ({ss} SS, n = {c_['n_models']} models): "
                     f"total cost {c_['spearman_wrmsse_vs_cost']:+.2f}, fill rate {c_['spearman_wrmsse_vs_fill']:+.2f}"
                     + (f", cost at matched fill {c_['spearman_wrmsse_vs_matched_fill_cost']:+.2f}" if c_.get("spearman_wrmsse_vs_matched_fill_cost") is not None else "")
                     + ". With 8 models these correlations are descriptive only.")


page()
