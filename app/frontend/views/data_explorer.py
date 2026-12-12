import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import SERIES, layout


@guard
def page():
    st.title("Data Explorer")
    st.caption("This dataset has a single retailer; country/store breakdown is not part of the modelled panel (91% of lines are UK). "
               "Filter by demand class (Syntetos–Boylan) and volume tier instead.")
    f = st.columns([2, 1, 1, 1])
    search = f[0].text_input("Search SKU or description", placeholder="e.g. heart, 85123A")
    dclass = f[1].selectbox("Demand class", ["(all)", "smooth", "erratic", "intermittent", "lumpy"])
    tier = f[2].selectbox("Volume tier", ["(all)", "high", "medium", "low"])
    sort = f[3].selectbox("Sort by", ["mean_daily_sales", "zero_share", "median_price", "sku"])
    prods = pd.DataFrame(get("/products", search=search or None, demand_class=None if dclass == "(all)" else dclass,
                             volume_tier=None if tier == "(all)" else tier, sort_by=sort))
    if prods.empty:
        st.warning("No SKU matches the filters."); return
    st.dataframe(prods.style.format({"mean_daily_sales": "{:.2f}", "zero_share": "{:.0%}", "median_price": "£{:.2f}"}),
                 hide_index=True, width="stretch", height=260)
    DESC = dict(zip(prods.sku, prods.description))
    sku = st.selectbox("SKU to inspect", prods.sku, format_func=lambda s: f"{s} — {DESC.get(s, '')}")
    h = get(f"/products/{sku}")
    d = pd.DataFrame({"date": pd.to_datetime(h["dates"]), "sales": h["sales"], "price": h["price"]})
    rng = st.slider("Date range", d.date.min().date(), d.date.max().date(), (d.date.min().date(), d.date.max().date()))
    d = d[(d.date.dt.date >= rng[0]) & (d.date.dt.date <= rng[1])]
    c = st.columns(4)
    c[0].metric("Units in range", f"{d.sales.sum():,.0f}")
    c[1].metric("Days with sales", f"{(d.sales > 0).mean():.0%}")
    c[2].metric("Mean daily units", f"{d.sales.mean():.2f}")
    c[3].metric("Median price", f"£{d.price.median():.2f}" if d.price.notna().any() else "–")
    fig = go.Figure()
    fig.add_bar(x=d.date, y=d.sales, name="Units", marker_color=SERIES[0])
    fig.add_scatter(x=d.date, y=d.sales.rolling(7, min_periods=1).mean(), name="7-day mean", line=dict(color=SERIES[1], width=2))
    st.plotly_chart(layout(fig, f"Daily units — {sku}", ytitle="Units"), width="stretch")
    a, b = st.columns(2)
    wk = d.assign(dow=d.date.dt.day_name().str[:3]).groupby("dow", sort=False).sales.mean().reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    a.plotly_chart(layout(go.Figure(go.Bar(x=wk.index, y=wk.values, marker_color=SERIES[0], name="Mean units")), "Mean units by weekday", 300), width="stretch")
    pp = d[d.sales > 0]
    b.plotly_chart(layout(go.Figure(go.Scatter(x=pp.price, y=pp.sales, mode="markers", marker=dict(color=SERIES[0], size=8, opacity=0.6), name="day")),
                          "Price vs units (days with sales)", 300).update_layout(hovermode="closest").update_xaxes(title="Price (£)"), width="stretch")
    st.caption("Lower prices on high-volume days mostly reflect quantity-tier (bulk) pricing, not promotions — see EDA findings.")


page()
