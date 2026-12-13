import pandas as pd
import streamlit as st

from app.frontend.api_client import get, guard
from app.frontend.ui import LABELS


@guard
def page():
    st.title("Experiment Tracking")
    st.caption("Every (model, origin) backtest run is stored in the application database (SQLite or PostgreSQL; synced from the run "
               "artifacts at API start-up) and logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).")
    runs = pd.DataFrame(get("/experiments", limit=5000))
    if runs.empty:
        st.warning("No experiment runs stored yet. Run `python scripts/run_experiments.py` (or `python scripts/sync_runs_to_db.py`)."); return
    man = get("/experiments/manifest")
    groups = sorted(runs.run_group.unique())
    default = man.get("run_tag") if man.get("run_tag") in groups else groups[0]
    c = st.columns([1, 1, 2])
    g = c[0].selectbox("Run group", groups, index=groups.index(default))
    split = c[1].radio("Split", ["all", "test", "validation"], horizontal=True)
    r = runs[runs.run_group == g].copy()
    if split != "all":
        r = r[r.split == split]
    if r.empty:
        st.info("No runs for this selection."); return
    met = pd.json_normalize(r["metrics"]).set_index(r.index)
    mcols = [m for m in ["WRMSSE", "RMSSE", "WAPE", "MAE", "RMSE"] if m in met]
    view = pd.concat([r[["id", "model", "origin_date", "split", "n_skus", "train_time_s", "infer_time_s", "created_at"]], met[mcols]], axis=1)
    view["model"] = view.model.map(lambda m: LABELS.get(m, m))
    c[2].metric("Runs shown", len(view))
    st.dataframe(view.sort_values(["origin_date", "WRMSSE"]).style.format({c: "{:.3f}" for c in ["train_time_s", "infer_time_s", *mcols]}),
                 hide_index=True, width="stretch", height=360)
    st.caption("`created_at` is when the row was copied into this database at API start-up, not when the experiment ran. "
               "The run's provenance (git commit, seed, data fingerprint) is in the reproducibility record below.")
    sel = st.selectbox("Inspect run", r["id"], format_func=lambda i: f"#{i} {r.set_index('id').loc[i, 'model']} @ {r.set_index('id').loc[i, 'origin_date']}")
    row = r.set_index("id").loc[sel]
    a, b = st.columns(2)
    a.write("**Parameters**"); a.json(row["params"])
    b.write("**Metrics**"); b.json(row["metrics"])

    if man.get("run_tag") == g:
        st.subheader("Reproducibility record of the served run")
        cfg, mm = man.get("config") or {}, man.get("model_manifest") or {}
        prov = cfg.get("provenance", {})
        k = st.columns(3)
        k[0].metric("Git commit", (prov.get("git_commit") or mm.get("git_commit") or "–")[:12])
        k[1].metric("Seed", (cfg.get("config") or {}).get("seed", "–"))
        k[2].metric("Panel SHA-256", (prov.get("data", {}).get("panel_sha256") or "–")[:12])
        with st.expander("Library versions, split and saved models"):
            st.json({"split": cfg.get("split"), "libraries": prov.get("libraries"), "backtest_models": mm.get("models"),
                     "production_models": mm.get("production_models")})

    st.subheader("Recent API predictions (stored)")
    log = pd.DataFrame(get("/predictions/log", limit=50))
    if len(log):
        st.dataframe(log[["id", "kind", "sku", "model", "created_at"]], hide_index=True, width="stretch")


page()
