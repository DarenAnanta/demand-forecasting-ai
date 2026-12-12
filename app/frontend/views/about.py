import pandas as pd
import streamlit as st

from app.frontend.api_client import get, guard


@guard
def page():
    a = get("/about")
    st.title("About / Research")
    st.markdown(f"### {a['title']}")
    st.markdown("""
**Problem.** Retail inventory decisions need demand forecasts at SKU level. This project compares baseline, statistical,
machine-learning and deep-learning forecasters on daily SKU demand and tests whether better forecasts lead to cheaper
inventory policies in simulation.

**Method.** Raw transactions → cleaning (duplicates, non-merchandise codes, cancellations matched to orders) → daily SKU panel →
rolling-origin backtest with 3 origins × 28-day horizon → metrics (MAE, RMSE, MAPE, sMAPE, WAPE, RMSSE, adapted WRMSSE) →
paired statistical tests → periodic-review (R, S) inventory simulation with assumed costs.
""")
    rep = a["data_report"]
    c = st.columns(4)
    c[0].metric("Raw rows", f"{rep['cleaning']['raw_rows']:,}")
    c[1].metric("Clean sales lines", f"{rep['cleaning']['clean_rows']:,}")
    c[2].metric("Merchandise SKUs", f"{rep['n_skus_all']:,}")
    c[3].metric("Modelled SKUs", f"{rep['n_skus_selected']:,}")
    st.write("**Cleaning steps (rows removed):**")
    st.dataframe(pd.Series(rep["cleaning"], name="rows").to_frame(), width="stretch")
    st.write("**Rolling origins:**", ", ".join(rep["origins"].values()))
    st.write("**Inventory assumptions:**"); st.json(a["inventory_assumptions"])
    st.subheader("Limitations")
    for item in a["limitations"]:
        st.markdown(f"- {item}")
    st.subheader("References")
    for r in a["references"]:
        doi = f" https://doi.org/{r['doi']}" if r.get("doi") else (f" {r['url']}" if r.get("url") else "")
        venue = r.get("journal") or r.get("booktitle") or r.get("publisher") or ""
        st.markdown(f"- {r.get('author', '')} ({r.get('year', '')}). *{r.get('title', '')}*. {venue}.{doi}")
    st.caption("Dataset: Chen, D. (2015). Online Retail. UCI Machine Learning Repository, CC BY 4.0.")


page()
