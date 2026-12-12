import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard, post
from app.frontend.ui import ACTUAL, LABELS, MODEL_COLOR, SERIES, layout


@guard
def page():
    st.title("Inventory Optimization")
    st.warning("The dataset contains no inventory, cost or lead-time data. All parameters below are **experimental assumptions** "
               "(defaults from configs/inventory.yaml) and results are simulations, not the retailer's real costs.")
    tab1, tab2, tab3 = st.tabs(["Single SKU", "Portfolio risk", "Policy comparison"])
    models = [m["name"] for m in get("/models") if m["available"]]
    with tab1:
        prods = pd.DataFrame(get("/products"))
        DESC = dict(zip(prods.sku, prods.description))
        c = st.columns([2, 1, 1])
        sku = c[0].selectbox("Product", prods.sku, format_func=lambda s: f"{s} — {DESC.get(s, '')}", key="inv_sku")
        model = c[1].selectbox("Forecast model", models, index=models.index("lightgbm") if "lightgbm" in models else 0, format_func=lambda m: LABELS[m], key="inv_model")
        mode = c[2].radio("Mode", ["backtest", "future"], key="inv_mode", help="backtest also simulates both policies against the actual demand of the final 28 days")
        with st.expander("Assumptions", expanded=True):
            p = st.columns(4)
            lt = p[0].number_input("Lead time (days)", 0, 60, 3)
            rp = p[1].number_input("Review period (days)", 1, 60, 7)
            sl = p[2].slider("Service level", 0.80, 0.995, 0.95, 0.005)
            init = p[3].number_input("Current inventory (units, blank = 7 days cover)", min_value=0.0, value=None, placeholder="auto")
            q = st.columns(4)
            hc = q[0].number_input("Holding cost (% of unit cost / year)", 0.0, 200.0, 25.0) / 100
            oc = q[1].number_input("Ordering cost (£ / order)", 0.0, 1000.0, 15.0)
            sp = q[2].number_input("Stockout penalty (% of price / unit)", 0.0, 500.0, 50.0) / 100
            uc = q[3].number_input("Unit cost (% of price)", 0.0, 100.0, 60.0) / 100
        r = post("/inventory/optimize", {"sku": sku, "model": model, "mode": mode, "lead_time_days": lt, "review_period_days": rp, "service_level": sl,
                                          "holding_cost_rate_annual": hc, "ordering_cost": oc, "stockout_penalty_ratio": sp, "unit_cost_ratio": uc,
                                          "current_inventory": init})
        rec = r["recommendation"]
        k = st.columns(6)
        k[0].metric("Forecast demand (28d)", f"{rec['forecast_total']:,.0f}")
        k[1].metric("Safety stock (R+L)", f"{rec['safety_stock']:,.0f}", help="z·σ·√(R+L) for the periodic-review order-up-to level")
        k[2].metric("Reorder point (L)", f"{rec['reorder_point']:,.0f}", help=f"continuous-review alternative: μ·L + z·σ·√L (SS over lead time = {rec['safety_stock_lead_time']:,.0f})")
        k[3].metric("Order-up-to level", f"{rec['order_up_to_level']:,.0f}")
        k[4].metric("Recommended order now", f"{rec['recommended_order_qty']:,.0f}")
        k[5].metric("EOQ (reference)", f"{rec['eoq']:,.0f}")
        k = st.columns(4)
        k[0].metric("Current inventory", f"{rec['current_inventory']:,.0f}")
        k[1].metric("Stockout risk in lead time", f"{rec['stockout_risk_lead_time']:.0%}")
        k[2].metric("Days of cover", f"{rec['days_of_cover']:.1f}" if rec["days_of_cover"] is not None else "∞")
        k[3].metric("Overstock flag", "YES" if rec["overstock_flag"] else "no")
        st.caption(f"σ (daily forecast error) = {rec['sigma_forecast_daily']:.2f} — {rec['sigma_source']}. z = {rec['assumptions']['z']:.3f}.")
        fig = go.Figure()
        if r["actual"]:
            fig.add_bar(x=r["dates"], y=r["actual"], name="Actual demand", marker_color="rgba(25,25,25,0.25)")
        fig.add_scatter(x=r["dates"], y=r["forecast"], name="Forecast", line=dict(color=MODEL_COLOR[model], width=2))
        fig.add_scatter(x=r["dates"], y=rec["projected_stock_no_order"], name="Projected stock (no new order)", line=dict(color=SERIES[7], width=1.5, dash="dot"))
        fig.add_hline(y=rec["reorder_point"], line_dash="dash", line_color=SERIES[3], annotation_text="ROP")
        st.plotly_chart(layout(fig, "Forecast demand and projected stock", 360, "Units"), width="stretch")
        if rec.get("simulation"):
            st.subheader("Simulation on actual demand (final 28 days)")
            sim = rec["simulation"]
            fig = go.Figure()
            for i, (name, s) in enumerate(sim.items()):
                fig.add_scatter(x=r["dates"], y=s["on_hand"], name=f"On hand — {name}", line=dict(color=[SERIES[1], MODEL_COLOR[model]][i], width=2))
            fig.add_bar(x=r["dates"], y=r["actual"], name="Demand", marker_color="rgba(25,25,25,0.2)")
            st.plotly_chart(layout(fig, None, 340, "Units"), width="stretch")
            kp = pd.DataFrame({n: s["kpi"] for n, s in sim.items()}).T
            st.dataframe(kp[["total_cost", "holding_cost", "ordering_cost", "stockout_cost", "fill_rate", "lost_units", "avg_on_hand_units", "n_orders"]]
                         .style.format({"total_cost": "£{:,.2f}", "holding_cost": "£{:,.2f}", "ordering_cost": "£{:,.2f}", "stockout_cost": "£{:,.2f}",
                                        "fill_rate": "{:.1%}", "lost_units": "{:,.0f}", "avg_on_hand_units": "{:,.1f}", "n_orders": "{:.0f}"}), width="stretch")
    with tab2:
        c = st.columns(3)
        m2 = c[0].selectbox("Model", models, index=models.index("lightgbm") if "lightgbm" in models else 0, format_func=lambda m: LABELS[m], key="risk_model")
        mode2 = c[1].radio("Mode", ["future", "backtest"], key="risk_mode")
        sort = c[2].selectbox("Sort by", ["stockout_risk_lead_time", "days_of_cover", "recommended_order_value", "forecast_total"])
        with st.spinner("Computing policy for every SKU…"):
            rk = get("/inventory/risk", model=m2, mode=mode2, sort_by=sort, limit=2000)
        s = rk["summary"]
        k = st.columns(4)
        k[0].metric("SKUs", s["n_skus"]); k[1].metric("High stockout risk (>50%)", s["high_stockout_risk_skus"])
        k[2].metric("Overstocked", s["overstock_skus"]); k[3].metric("Recommended order value (at cost)", f"£{s['total_recommended_order_value']:,.0f}")
        st.caption(rk["note"])
        df = pd.DataFrame(rk["rows"])
        st.dataframe(df.style.format({"price": "£{:.2f}", "forecast_total": "{:,.0f}", "current_inventory": "{:,.0f}", "safety_stock": "{:,.0f}", "reorder_point": "{:,.0f}",
                                      "order_up_to_level": "{:,.0f}", "recommended_order_qty": "{:,.0f}", "recommended_order_value": "£{:,.0f}",
                                      "stockout_risk_lead_time": "{:.0%}", "days_of_cover": "{:.1f}"}), hide_index=True, width="stretch", height=480)
    with tab3:
        inv = get("/inventory/summary")
        summ = inv["summary"]
        if not summ:
            st.warning("Run scripts/run_inventory.py first."); return
        pooled = pd.DataFrame(summ["pooled"])
        st.write(f"Simulated windows: {', '.join(summ['origins_simulated'])} (origins); service level {summ['service_level']:.0%}. "
                 "Forecast σ for each window comes from the previous origin (out-of-sample).")
        st.dataframe(pooled.style.format({c: "£{:,.0f}" for c in ["total_cost", "holding_cost", "ordering_cost", "stockout_cost", "avg_inventory_value"]}
                                         | {"fill_rate": "{:.1%}", "stockout_day_rate": "{:.1%}", "overstock_day_share": "{:.1%}", "cost_vs_baseline_pct": "{:+.1f}%",
                                            "lost_units": "{:,.0f}", "n_orders": "{:,.0f}"}), hide_index=True, width="stretch")
        sw = pd.DataFrame(inv["sweep"])
        g = sw.groupby(["policy", "service_level"]).agg(cost=("total_cost", "sum"), fill=("fill_rate", "mean")).reset_index()
        fig = go.Figure()
        for i, pol in enumerate(["baseline_ma28", "forecast_seasonal_naive", "forecast_arima", "forecast_random_forest", "forecast_lightgbm", "forecast_lstm"]):
            gg = g[g.policy == pol]
            if len(gg):
                fig.add_scatter(x=gg.fill, y=gg.cost, mode="lines+markers", name=pol, line=dict(color=SERIES[i], width=2), marker=dict(size=8),
                                text=gg.service_level, hovertemplate="SL %{text:.0%}: fill %{x:.1%}, cost £%{y:,.0f}<extra>" + pol + "</extra>")
        st.plotly_chart(layout(fig, "Cost vs fill rate across target service levels", 400, "Total cost (£)").update_layout(hovermode="closest").update_xaxes(title="Fill rate"),
                        width="stretch")
        cm = pd.DataFrame(summ.get("cost_at_matched_fill", []))
        if len(cm):
            st.write("**Total cost at matched achieved fill rate** (interpolated on each policy's curve — the fair comparison, since a target service level yields different realised fill rates per policy):")
            st.dataframe(cm.set_index("policy").style.format("{:,.0f}").format({"mean_vs_baseline_pct": "{:+.2f}%"}), width="stretch")
        st.write("Paired Wilcoxon test of per-SKU total cost vs baseline (Holm-adjusted):")
        st.dataframe(pd.DataFrame(inv["wilcoxon"]).style.format({"median_diff_cost": "{:+.2f}", "share_cheaper": "{:.0%}", "p_value": "{:.2e}", "p_holm": "{:.2e}"}),
                     hide_index=True, width="stretch")
        sp = summ["spearman_wrmsse_vs_total_cost"]
        st.write(f"Spearman correlation between model WRMSSE and simulated total cost: ρ = {sp['rho']:.2f} (p = {sp['p']:.3f}, n = {sp['n_models']} models).")


page()
