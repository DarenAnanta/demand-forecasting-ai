import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import LABELS, SERIES, fmt_num, layout


@guard
def page():
    st.title("Demand Forecasting & Inventory Optimization")
    st.caption("UCI Online Retail dataset · 8 forecasting models evaluated with rolling-origin backtesting · simulated inventory policies")
    o = get("/overview")
    c = st.columns(5)
    c[0].metric("SKUs modelled", fmt_num(o["n_skus_modelled"]), help=f"of {o['n_skus_all']} merchandise SKUs; selection uses pre-backtest data only")
    c[1].metric("Revenue covered", f"{100 * o['selected_share_of_revenue']:.0f}%")
    c[2].metric("History", f"{o['n_days']} days", help=" → ".join(o["date_range"]))
    c[3].metric("Total units (all SKUs)", fmt_num(o["total_units"]))
    c[4].metric("Best model (test WRMSSE)", LABELS.get(o["best_model_test_wrmsse"], "–"))

    d = pd.DataFrame(o["daily"]); d["dates"] = pd.to_datetime(d["dates"])
    d["ma28"] = d["units"].where(d["units"] > 0).rolling(28, min_periods=14).mean()
    fig = go.Figure()
    fig.add_bar(x=d.dates, y=d.units, name="Daily units", marker_color=SERIES[0], opacity=0.35)
    fig.add_scatter(x=d.dates, y=d.ma28, name="28-day mean (open days)", line=dict(color=SERIES[0], width=2))
    st.plotly_chart(layout(fig, "Total daily units sold", ytitle="Units"), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Forecast summary — test window")
        t = pd.DataFrame(o["forecast_summary"])
        if len(t):
            t = t.assign(Model=t.model.map(LABELS))[["Model", "WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE", "train_time_s"]].sort_values("WRMSSE")
            st.dataframe(t.style.format({"WRMSSE": "{:.3f}", "RMSSE": "{:.3f}", "WAPE": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "train_time_s": "{:.1f}"}),
                         hide_index=True, width="stretch")
            st.caption(f"Forecast origin {o['test_origin_date']}, horizon 28 days. WRMSSE = adapted 3-level version.")
    with right:
        st.subheader("Inventory simulation (assumed costs)")
        inv = pd.DataFrame(o["inventory_pooled"])
        if len(inv):
            inv = inv[["policy", "total_cost", "fill_rate", "cost_vs_baseline_pct"]]
            st.dataframe(inv.style.format({"total_cost": "£{:,.0f}", "fill_rate": "{:.1%}", "cost_vs_baseline_pct": "{:+.1f}%"}), hide_index=True, width="stretch")
            st.caption("Costs are simulated from configurable assumptions, not the retailer's real costs.")
    st.subheader("Demand profile of modelled SKUs")
    a, b = st.columns(2)
    for col, key, order, title in [(a, "demand_class_counts", ["smooth", "erratic", "intermittent", "lumpy"], "Demand class (Syntetos–Boylan)"),
                                   (b, "volume_tier_counts", ["low", "medium", "high"], "Volume tier (tertiles of mean daily units)")]:
        sr = pd.Series(o[key]).reindex(order).fillna(0)
        fig = go.Figure(go.Bar(x=sr.values, y=sr.index, orientation="h", marker_color=SERIES[0], text=sr.astype(int), textposition="outside",
                               hovertemplate="%{y}: %{x} SKUs<extra></extra>"))
        col.plotly_chart(layout(fig, title, 260).update_layout(hovermode="closest").update_xaxes(title="SKUs"), width="stretch")


page()
