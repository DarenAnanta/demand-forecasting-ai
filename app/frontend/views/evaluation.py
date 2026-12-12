import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import LABELS, MODEL_COLOR, MODEL_ORDER, layout


@guard
def page():
    st.title("Model Evaluation")
    e = get("/evaluation")
    st.info(e["note"] + " MAPE ignores days with zero demand (coverage reported). Lower is better for every metric.")
    t = pd.DataFrame(e["test_origin"])
    if t.empty:
        st.warning("No evaluation results yet. Run scripts/run_experiments.py and scripts/evaluate.py."); return
    t["Model"] = t.model.map(LABELS)
    st.subheader("Test window (final 28 days)")
    cols = ["Model", "family", "MAE", "RMSE", "MAPE", "MAPE_coverage", "sMAPE", "WAPE", "RMSSE", "WRMSSE", "train_time_s", "infer_time_s"]
    st.dataframe(t[cols].sort_values("WRMSSE").style.format({c: "{:.3f}" for c in cols[2:]}).highlight_min(subset=["MAE", "RMSE", "WAPE", "RMSSE", "WRMSSE"], color="#d6e8fa"),
                 hide_index=True, width="stretch")
    a, b = st.columns(2)
    metric = a.selectbox("Metric", ["WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE", "sMAPE"])
    tt = t.sort_values(metric)
    a.plotly_chart(layout(go.Figure(go.Bar(y=tt.Model, x=tt[metric], orientation="h", marker_color=[MODEL_COLOR[m] for m in tt.model],
                                           text=tt[metric].round(3), textposition="outside", hovertemplate="%{y}: %{x:.4f}<extra></extra>")), f"{metric} — test window", 360)
                    .update_layout(hovermode="closest").update_yaxes(autorange="reversed"), width="stretch")
    allo = pd.DataFrame(e["all_origins"])
    fig = go.Figure()
    for m in MODEL_ORDER:
        g = allo[allo.model == m].sort_values("origin")
        if len(g):
            fig.add_scatter(x=g.origin_date, y=g[metric], name=LABELS[m], mode="lines+markers", line=dict(color=MODEL_COLOR[m], width=2), marker=dict(size=8))
    b.plotly_chart(layout(fig, f"{metric} at each rolling origin", 360), width="stretch")

    st.subheader("Mean over the 3 rolling origins")
    mo = pd.DataFrame(e["mean_over_origins"]).assign(Model=lambda d: d.model.map(LABELS))
    st.dataframe(mo.drop(columns="model").set_index("Model").style.format("{:.3f}"), width="stretch")

    st.subheader("Accuracy by horizon")
    wh = pd.DataFrame(e["wape_by_h"])
    fig = go.Figure()
    for m in MODEL_ORDER:
        g = wh[wh.model == m]
        if len(g):
            fig.add_scatter(x=g.h, y=g.WAPE, name=LABELS[m], line=dict(color=MODEL_COLOR[m], width=2))
    st.plotly_chart(layout(fig, "WAPE by days ahead (3 origins pooled)", 380, "WAPE").update_xaxes(title="Horizon (days)"), width="stretch")
    hb = pd.DataFrame(e["by_horizon_bucket"])
    st.dataframe(hb.pivot(index="model", columns="bucket", values="RMSSE")[["h1-7", "h8-14", "h15-28"]].rename(index=LABELS).style.format("{:.3f}").highlight_min(color="#d6e8fa"),
                 width="stretch")

    st.subheader("Accuracy by product characteristics (mean RMSSE)")
    a, b = st.columns(2)
    dc = pd.DataFrame(e["by_demand_class"])
    a.dataframe(dc.pivot(index="model", columns="demand_class", values="mean").rename(index=LABELS).style.format("{:.3f}").highlight_min(color="#d6e8fa"), width="stretch")
    vt = pd.DataFrame(e["by_volume_tier"])
    b.dataframe(vt.pivot(index="model", columns="volume_tier", values="mean").rename(index=LABELS)[["low", "medium", "high"]].style.format("{:.3f}").highlight_min(color="#d6e8fa"),
                width="stretch")

    st.subheader("Statistical significance")
    s = e["statistical_tests"].get("friedman_test_origin", {})
    if s:
        st.write(f"Friedman test on per-SKU RMSSE (test window): χ² = {s['statistic']:.1f}, p = {s['p_value']:.2e}, n = {s['n_skus']} SKUs.")
    w = pd.DataFrame(e["wilcoxon_vs_arima"])
    if len(w):
        st.write("Paired Wilcoxon signed-rank tests vs AutoARIMA (per-SKU RMSSE, 3 origins pooled, Holm-adjusted):")
        st.dataframe(w.assign(model=w.model.map(LABELS)).style.format({"median_diff": "{:+.4f}", "share_better": "{:.0%}", "p_value": "{:.2e}", "p_holm": "{:.2e}"}),
                     hide_index=True, width="stretch")
    fi = pd.DataFrame(e["feature_importance"])
    if len(fi):
        fi.columns = ["feature", "importance"]
        st.plotly_chart(layout(go.Figure(go.Bar(y=fi.feature, x=fi.importance, orientation="h", marker_color=MODEL_COLOR["lightgbm"])), "LightGBM feature importance (top 20)", 480)
                        .update_layout(hovermode="closest").update_yaxes(autorange="reversed"), width="stretch")


page()
