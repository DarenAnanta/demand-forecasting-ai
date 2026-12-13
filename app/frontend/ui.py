"""Shared chart helpers (validated reference palette, hover tooltips on all charts)."""
from __future__ import annotations

import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_ORDER = ["naive", "seasonal_naive", "moving_average", "arima", "random_forest", "xgboost", "lightgbm", "lstm"]
MODEL_COLOR = {m: SERIES[i] for i, m in enumerate(MODEL_ORDER)}
LABELS = {"naive": "Naive", "seasonal_naive": "Seasonal Naive", "moving_average": "Moving Average", "arima": "AutoARIMA",
          "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM", "lstm": "LSTM"}
ACTUAL = "#191919"


def layout(fig: go.Figure, title: str | None = None, height: int = 380, ytitle: str | None = None) -> go.Figure:
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified", legend=dict(orientation="h", y=-0.18),
                      font=dict(size=12), yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


def fmt_num(v: float, d: int = 0) -> str:
    return "–" if v is None else f"{v:,.{d}f}"


def fmt_pct(v: float | None, d: int = 1) -> str:
    return "–" if v is None else f"{100 * v:.{d}f}%"


def policy_label(p: str) -> str:
    """Inventory policy id (``baseline_ma28`` or ``<model>|<ss method>``) -> readable label."""
    if p == "baseline_ma28":
        return "Baseline (MA-28, no model)"
    m, _, ss = p.partition("|")
    return f"{LABELS.get(m, m)} + {ss} SS" if ss else LABELS.get(m, m)


def default_index(names: list[str], preferred: str | None) -> int:
    """Index of the preferred model (the recommended one), falling back to LightGBM, then the first entry."""
    for m in (preferred, "lightgbm"):
        if m in names:
            return names.index(m)
    return 0
