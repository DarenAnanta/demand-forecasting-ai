import pandas as pd
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import LABELS


@guard
def page():
    st.title("Experiment Tracking")
    st.caption("Every (model, origin) run is stored in the application database and logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).")
    runs = pd.DataFrame(get("/experiments"))
    if runs.empty:
        st.warning("No experiment runs stored yet."); return
    groups = sorted(runs.run_group.unique())
    g = st.selectbox("Run group", groups, index=groups.index("main") if "main" in groups else 0)
    r = runs[runs.run_group == g].copy()
    met = pd.json_normalize(r["metrics"]).set_index(r.index)
    view = pd.concat([r[["id", "model", "origin_date", "n_skus", "train_time_s", "infer_time_s", "created_at"]], met[["WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE"]]], axis=1)
    view["model"] = view.model.map(LABELS)
    st.dataframe(view.sort_values(["origin_date", "WRMSSE"]).style.format({c: "{:.3f}" for c in ["train_time_s", "infer_time_s", "WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE"]}),
                 hide_index=True, width="stretch")
    sel = st.selectbox("Inspect run", r["id"], format_func=lambda i: f"#{i} {r.set_index('id').loc[i, 'model']} @ {r.set_index('id').loc[i, 'origin_date']}")
    row = r.set_index("id").loc[sel]
    a, b = st.columns(2)
    a.write("**Parameters**"); a.json(row["params"])
    b.write("**Metrics**"); b.json(row["metrics"])
    st.subheader("Recent API predictions (stored)")
    log = pd.DataFrame(get("/predictions/log", limit=50))
    if len(log):
        st.dataframe(log[["id", "kind", "sku", "model", "created_at"]], hide_index=True, width="stretch")


page()
