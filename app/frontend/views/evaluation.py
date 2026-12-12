import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import LABELS, MODEL_COLOR, MODEL_ORDER, layout

HL = "#d6e8fa"


def _p(v: float) -> str:
    return "<1e-4" if v < 1e-4 else f"{v:.4f}"


@guard
def page():
    st.title("Model Evaluation")
    e = get("/evaluation")
    st.info(e["note"] + " Headline numbers use the 3 TEST windows only; the 2 validation windows were used for tuning. "
            "MAPE ignores zero-demand days (coverage reported). Lower is better for every error metric.")
    t = pd.DataFrame(e["main_test"])
    if t.empty:
        st.warning("No evaluation results yet. Run scripts/run_experiments.py and scripts/evaluate.py."); return
    t["Model"] = t.model.map(LABELS)
    sel = e.get("model_selection") or {}
    if sel:
        st.success(f"Lowest WRMSSE: **{LABELS.get(sel['lowest_wrmsse'])}** · not significantly worse: "
                   f"{', '.join(LABELS.get(m, m) for m in sel['top_group'])} · recommended: **{LABELS.get(sel['recommended'])}**")
        with st.expander("Model-selection rule (fixed before the final run)"):
            st.markdown(sel["rule"])

    st.subheader("Main comparison — 3 test windows")
    t["WRMSSE 95% CI"] = t.apply(lambda r: f"[{r.WRMSSE_ci_low:.3f}, {r.WRMSSE_ci_high:.3f}]", axis=1)
    t["Sig. worse"] = t.declared_worse.map({True: "yes", False: "no"})
    cols = ["Model", "WRMSSE", "WRMSSE 95% CI", "WRMSSE_by_origin", "RMSSE", "WAPE", "MAE", "RMSE", "MAPE", "MAPE_coverage", "bias", "train_s", "Sig. worse"]
    num = ["WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE", "MAPE", "MAPE_coverage", "train_s"]
    st.dataframe(t[cols].sort_values("WRMSSE").style.format({c: "{:.3f}" for c in num} | {"bias": "{:+.1%}"})
                 .highlight_min(subset=["WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE"], color=HL), hide_index=True, width="stretch")
    st.caption("CI: paired SKU bootstrap. `Sig. worse`: bootstrap CI of the difference to the lowest-WRMSSE model excludes 0 AND the "
               "Holm-adjusted Diebold-Mariano test is significant (α = 0.05).")

    a, b = st.columns(2)
    metric = a.selectbox("Metric", ["WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE"])
    tt = t.sort_values(metric)
    fig = go.Figure(go.Bar(y=tt.Model, x=tt[metric], orientation="h", marker_color=[MODEL_COLOR[m] for m in tt.model],
                           text=tt[metric].round(3), textposition="outside", hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    if metric == "WRMSSE":  # value labels inside the bars so they do not collide with the CI whiskers
        fig.update_traces(textposition="inside", insidetextanchor="end", textfont=dict(color="white"))
        fig.update_traces(error_x=dict(type="data", symmetric=False, array=tt.WRMSSE_ci_high - tt.WRMSSE, arrayminus=tt.WRMSSE - tt.WRMSSE_ci_low,
                                       color="#8a8a8a"))
    a.plotly_chart(layout(fig, f"{metric} — test windows", 380).update_layout(hovermode="closest").update_yaxes(autorange="reversed"), width="stretch")
    allo = pd.DataFrame(e["all_origins"])
    fig = go.Figure()
    for m in MODEL_ORDER:
        g = allo[allo.model == m].sort_values("origin")
        if len(g) and metric in g:
            fig.add_scatter(x=g.origin_date, y=g[metric], name=LABELS[m], mode="lines+markers", line=dict(color=MODEL_COLOR[m], width=2), marker=dict(size=8))
    if len(allo):
        first_test = allo[allo.split == "test"].origin_date.min()
        fig.add_vline(x=first_test, line_dash="dash", line_color="gray")
        fig.add_annotation(x=first_test, y=1, yref="paper", text="validation | test", showarrow=False, font=dict(size=10, color="gray"))
    b.plotly_chart(layout(fig, f"{metric} at each rolling origin", 380), width="stretch")

    st.subheader("Horizon analysis")
    cum = pd.DataFrame(e["cumulative_horizon"])
    a, b = st.columns([2, 3])
    if len(cum):
        a.write("WRMSSE over the first H days of each forecast")
        a.dataframe(cum.pivot(index="model", columns="horizon", values="WRMSSE").reindex([m for m in MODEL_ORDER if m in set(cum.model)])
                    .rename(index=LABELS).rename(columns=lambda c: f"H={c}").style.format("{:.3f}").highlight_min(color=HL), width="stretch")
    wh = pd.DataFrame(e["wape_by_h"])
    fig = go.Figure()
    for m in MODEL_ORDER:
        g = wh[wh.model == m]
        if len(g):
            fig.add_scatter(x=g.h, y=g.WAPE, name=LABELS[m], line=dict(color=MODEL_COLOR[m], width=2))
    b.plotly_chart(layout(fig, "WAPE by days ahead (gaps = closed Saturdays)", 360, "WAPE").update_xaxes(title="Horizon (days)"), width="stretch")

    st.subheader("Accuracy by product characteristics (mean RMSSE)")
    a, b = st.columns(2)
    dc = pd.DataFrame(e["by_demand_class"])
    a.dataframe(dc.pivot(index="model", columns="demand_class", values="mean").rename(index=LABELS).style.format("{:.3f}").highlight_min(color=HL), width="stretch")
    vt = pd.DataFrame(e["by_volume_tier"])
    b.dataframe(vt.pivot(index="model", columns="volume_tier", values="mean").rename(index=LABELS)[["low", "medium", "high"]].style.format("{:.3f}")
                .highlight_min(color=HL), width="stretch")

    st.subheader("Statistical tests")
    dm = pd.DataFrame(e["dm_tests"])
    if len(dm):
        st.write("Diebold-Mariano tests (HAC variance, HLN correction, Holm-adjusted). Negative statistic = first model more accurate.")
        dm = dm.assign(Pair=dm.model_a.map(LABELS) + " vs " + dm.model_b.map(LABELS))
        st.dataframe(dm[["Pair", "dm_weighted", "p_weighted_holm", "dm_total", "p_total_holm"]]
                     .style.format({"dm_weighted": "{:+.2f}", "dm_total": "{:+.2f}", "p_weighted_holm": _p, "p_total_holm": _p}),
                     hide_index=True, width="stretch", height=300)
    s = (e.get("statistical_tests") or {}).get("friedman", {})
    if s:
        st.write(f"Friedman test on per-SKU RMSSE (SKU × test window): χ² = {s['statistic']:.1f}, p = {s['p_value']:.2e}, n = {s['n']}.")
    w = pd.DataFrame(e["wilcoxon_vs_arima"])
    if len(w):
        st.write("Wilcoxon signed-rank tests vs AutoARIMA (per-SKU RMSSE, Holm-adjusted):")
        st.dataframe(w.assign(model=w.model.map(LABELS)).style.format({"median_diff": "{:+.4f}", "share_better": "{:.0%}", "p_value": _p, "p_holm": _p}),
                     hide_index=True, width="stretch")

    st.subheader("Residual analysis")
    r = pd.DataFrame(e["residual_analysis"])
    if len(r):
        r = r.assign(model=r.model.map(LABELS))
        st.dataframe(r.style.format({c: "{:+.1%}" for c in r.columns if c.startswith("bias")} |
                                    {"share_sq_error_top1pct_points": "{:.1%}", "ljung_box_p_total_residual_lag7": _p, "closed_day_forecast_share": "{:.2%}"}),
                     hide_index=True, width="stretch")
        st.caption("bias = (Σforecast − Σactual)/Σactual. Top-1% share = how much of the squared error comes from the 1% largest errors (demand spikes).")
    dw = pd.DataFrame(e["bias_by_weekday"])
    if len(dw):
        fig = go.Figure()
        for m in MODEL_ORDER:
            g = dw[dw.model == m]
            if len(g):
                fig.add_scatter(x=g.dow, y=g.bias, name=LABELS[m], mode="lines+markers", line=dict(color=MODEL_COLOR[m], width=2), marker=dict(size=8))
        fig.add_hline(y=0, line_color="gray")
        st.plotly_chart(layout(fig, "Relative bias by weekday (Saturday closed)", 340).update_yaxes(tickformat="+.0%"), width="stretch")

    ab = pd.DataFrame(e["ablation"])
    if len(ab):
        st.subheader("Ablation study")
        st.dataframe(ab[["variant", "base", "WRMSSE", "WRMSSE_base", "delta_WRMSSE", "delta_WAPE", "dm_stat_vs_base", "p_holm"]]
                     .style.format({"WRMSSE": "{:.3f}", "WRMSSE_base": "{:.3f}", "delta_WRMSSE": "{:+.3f}", "delta_WAPE": "{:+.3f}",
                                    "dm_stat_vs_base": "{:+.2f}", "p_holm": _p}), hide_index=True, width="stretch")
        st.caption("Positive Δ = removing the component makes the model worse.")

    fi = pd.DataFrame(e["feature_importance"])
    if len(fi):
        fi.columns = ["feature", "importance"]
        st.plotly_chart(layout(go.Figure(go.Bar(y=fi.feature, x=fi.importance, orientation="h", marker_color=MODEL_COLOR["lightgbm"])),
                               "LightGBM feature importance (split share, top 20)", 480)
                        .update_layout(hovermode="closest").update_yaxes(autorange="reversed"), width="stretch")
    v = pd.DataFrame(e["validation"])
    if len(v):
        with st.expander("Validation windows (used for tuning only)"):
            st.dataframe(v.assign(model=v.model.map(LABELS)).style.format({c: "{:.3f}" for c in ["WRMSSE", "RMSSE", "WAPE", "MAE"]}),
                         hide_index=True, width="stretch")


page()
