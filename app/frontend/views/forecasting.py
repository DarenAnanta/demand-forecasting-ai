import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard, post
from app.frontend.ui import ACTUAL, LABELS, MODEL_COLOR, SERIES, default_index, layout


@guard
def page():
    st.title("Demand Forecasting")
    all_models = get("/models")
    rec_model = get("/overview").get("recommended_model")  # pre-registered rule (Model Evaluation page)
    prods = pd.DataFrame(get("/products"))
    DESC = dict(zip(prods.sku, prods.description))
    c = st.columns([2, 1, 1, 1])
    sku = c[0].selectbox("Product", prods.sku, format_func=lambda s: f"{s} — {DESC.get(s, '')}")
    mode = c[3].radio("Mode", ["backtest", "future"],
                      help="backtest: forecast the last test window (from its origin, model fitted at that origin) and compare to actuals; "
                           "future: forecast after the last observed day with the model refitted on all data")
    names = [m["name"] for m in all_models if m["available" if mode == "backtest" else "available_future"]]
    model = c[1].selectbox("Model", names, index=default_index(names, rec_model), format_func=lambda m: LABELS[m])
    horizon = c[2].select_slider("Horizon (days)", [7, 14, 21, 28], value=28)
    if st.button("Run forecast", type="primary") or "fc" not in st.session_state or st.session_state.get("fc_key") != (sku, model, horizon, mode):
        with st.spinner("Forecasting…" + (" (LSTM runs in a separate process)" if model == "lstm" else "")):
            st.session_state.fc = post("/forecast", {"sku": sku, "model": model, "horizon": horizon, "mode": mode})
            st.session_state.fc_key = (sku, model, horizon, mode)
    r = st.session_state.fc
    fig = go.Figure()
    fig.add_scatter(x=r["history_dates"], y=r["history"], name="History", line=dict(color=SERIES[0], width=1.5))
    if r["actual"]:
        fig.add_scatter(x=r["dates"], y=r["actual"], name="Actual", line=dict(color=ACTUAL, width=2))
    fig.add_scatter(x=r["dates"], y=r["forecast"], name=f"Forecast ({LABELS[r['model']]})", line=dict(color=MODEL_COLOR[r["model"]], width=2.5, dash="dot"))
    fig.add_vline(x=r["origin_date"], line_width=1, line_dash="dash", line_color="gray")
    st.plotly_chart(layout(fig, f"{sku}: forecast from origin {r['origin_date']}", 420, "Units"), width="stretch")
    k = st.columns(5)
    k[0].metric("Forecast total", f"{sum(r['forecast']):,.0f} units")
    if r["metrics"]:
        k[1].metric("Actual total", f"{sum(r['actual']):,.0f} units")
        k[2].metric("MAE", f"{r['metrics']['MAE']:.2f}")
        k[3].metric("RMSE", f"{r['metrics']['RMSE']:.2f}")
        k[4].metric("WAPE", f"{r['metrics']['WAPE']:.2f}" if r["metrics"]["WAPE"] is not None else "–")
    st.caption(f"Produced live by the trained {LABELS[r['model']]} model; prediction stored in the database (request id {r['request_id']}). "
               "Closed days (learned operating calendar) are forecast as zero.")

    st.subheader("All models on this SKU (stored rolling-origin backtests)")
    bt = pd.DataFrame(get(f"/backtest/{sku}")["rows"])
    if len(bt):
        odates = pd.to_datetime(bt.groupby("origin").date.min()).map(lambda d: (d.date() - datetime.timedelta(days=1)).isoformat())
        origin = st.selectbox("Origin", sorted(bt.origin.unique()), index=len(bt.origin.unique()) - 1, format_func=lambda o: f"{odates[o]} (day {o})")
        b = bt[bt.origin == origin]
        present = set(b.model)
        sel = st.multiselect("Models", [m for m in LABELS if m in present], default=[m for m in ["seasonal_naive", "arima", "lightgbm", "lstm"] if m in present],
                             format_func=lambda m: LABELS[m])
        fig = go.Figure()
        a = b[b.model == b.model.iloc[0]].sort_values("date")
        fig.add_scatter(x=a.date, y=a.y, name="Actual", line=dict(color=ACTUAL, width=2.5))
        for m in sel:
            g = b[b.model == m].sort_values("date")
            fig.add_scatter(x=g.date, y=g.yhat, name=LABELS[m], line=dict(color=MODEL_COLOR[m], width=1.6))
        st.plotly_chart(layout(fig, None, 380, "Units"), width="stretch")
        err = b.assign(ae=(b.y - b.yhat).abs()).groupby("model").agg(MAE=("ae", "mean"), forecast_total=("yhat", "sum"), actual_total=("y", "sum")).reset_index()
        err["model"] = err.model.map(LABELS)
        st.dataframe(err.sort_values("MAE").style.format({"MAE": "{:.2f}", "forecast_total": "{:,.0f}", "actual_total": "{:,.0f}"}), hide_index=True, width="stretch")


page()
