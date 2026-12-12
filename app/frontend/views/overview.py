import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import LABELS, SERIES, fmt_num, layout, policy_label


@guard
def page():
    st.title("Demand Forecasting & Inventory Optimization")
    st.caption("UCI Online Retail dataset · 8 forecasting models · rolling-origin backtest (2 validation + 3 test windows of 28 days) · "
               "simulated inventory policies with assumed costs")
    o = get("/overview")
    c = st.columns(5)
    c[0].metric("SKUs modelled", fmt_num(o["n_skus_modelled"]), help=f"of {o['n_skus_all']} merchandise SKUs; selected with data known at the first forecast origin only")
    c[1].metric("Revenue covered", f"{100 * o['selected_share_of_revenue']:.0f}%" if o.get("selected_share_of_revenue") else "–")
    c[2].metric("History", f"{o['n_days']} days", help=" → ".join(o["date_range"]))
    c[3].metric("Lowest test WRMSSE", LABELS.get(o.get("lowest_wrmsse_model"), "–"))
    c[4].metric("Recommended model", LABELS.get(o.get("recommended_model"), "–"),
                help="Best mean rank on RMSSE, WAPE, MAE and |bias| among models not significantly worse than the lowest-WRMSSE model "
                     "(bootstrap CI and Diebold-Mariano, Holm). See Model Evaluation.")

    d = pd.DataFrame(o["daily"]); d["dates"] = pd.to_datetime(d["dates"])
    d["ma28"] = d["units"].where(d["units"] > 0).rolling(28, min_periods=14).mean()
    fig = go.Figure()
    fig.add_bar(x=d.dates, y=d.units, name="Daily units", marker_color=SERIES[0], opacity=0.35)
    fig.add_scatter(x=d.dates, y=d.ma28, name="28-day mean (open days)", line=dict(color=SERIES[0], width=2))
    for i, od in enumerate(o.get("test_origins") or []):
        fig.add_vline(x=od, line_width=1, line_dash="dash", line_color="gray")
        fig.add_annotation(x=od, y=1, yref="paper", text=f"test {i + 1}", showarrow=False, font=dict(size=10, color="gray"), xanchor="left")
    st.plotly_chart(layout(fig, "Total daily units sold (dashed lines: test forecast origins)", ytitle="Units"), width="stretch")
    cal = o.get("operating_calendar") or {}
    if cal:
        st.caption(f"Operating calendar learned from the sales history: closed on {', '.join(cal['closed_weekdays']) or 'no weekday'}"
                   f"{', UK bank holidays' if cal.get('closes_on_bank_holidays') else ''}"
                   f"{', year-end shutdown ' + cal['year_end_shutdown'] if cal.get('year_end_shutdown') else ''}. "
                   "Every model forecasts zero on closed days.")

    left, right = st.columns(2)
    with left:
        st.subheader("Forecast accuracy — 3 test windows")
        t = pd.DataFrame(o["forecast_summary"])
        if len(t):
            t = t.assign(Model=t.model.map(LABELS))[["Model", "WRMSSE", "RMSSE", "WAPE", "MAE", "bias"]].sort_values("WRMSSE")
            st.dataframe(t.style.format({"WRMSSE": "{:.3f}", "RMSSE": "{:.3f}", "WAPE": "{:.3f}", "MAE": "{:.2f}", "bias": "{:+.1%}"}),
                         hide_index=True, width="stretch")
            st.caption(f"Test origins {', '.join(o.get('test_origins') or [])}; horizon 28 days. WRMSSE = adapted 3-level version.")
        else:
            st.info("No evaluation results yet (run `make experiments evaluate`).")
    with right:
        st.subheader("Inventory simulation (assumed costs)")
        inv = pd.DataFrame(o["inventory_pooled"])
        if len(inv):
            inv = inv.assign(Policy=inv.policy.map(policy_label))[["Policy", "total_cost", "fill_rate", "cost_vs_baseline_pct"]]
            st.dataframe(inv.style.format({"total_cost": "£{:,.0f}", "fill_rate": "{:.1%}", "cost_vs_baseline_pct": "{:+.1f}%"}),
                         hide_index=True, width="stretch", height=300)
            st.caption("Simulated with configurable assumptions (configs/inventory.yaml), not the retailer's real costs.")
        else:
            st.info("No inventory results yet (run `make inventory`).")
    st.subheader("Demand profile of modelled SKUs")
    a, b = st.columns(2)
    for col, key, order, title in [(a, "demand_class_counts", ["smooth", "erratic", "intermittent", "lumpy"], "Demand class (Syntetos–Boylan)"),
                                   (b, "volume_tier_counts", ["low", "medium", "high"], "Volume tier (tertiles of mean daily units)")]:
        sr = pd.Series(o[key]).reindex(order).fillna(0)
        fig = go.Figure(go.Bar(x=sr.values, y=sr.index, orientation="h", marker_color=SERIES[0], text=sr.astype(int), textposition="outside",
                               hovertemplate="%{y}: %{x} SKUs<extra></extra>"))
        col.plotly_chart(layout(fig, title, 260).update_layout(hovermode="closest").update_xaxes(title="SKUs"), width="stretch")


page()
