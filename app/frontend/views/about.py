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

**Method.** Raw transactions → cleaning (duplicates, non-merchandise codes; cancellations matched to orders *point-in-time*:
a sale is removed only from the forecast origins after which it was cancelled) → daily SKU panel → operating calendar learned
from history (closed days forecast as zero by every model) → rolling-origin backtest: 2 validation origins (tuning) + 3 test
origins × 28-day horizon → metrics (MAE, RMSE, MAPE, WAPE, RMSSE, adapted WRMSSE) → bootstrap CIs, Diebold-Mariano,
Wilcoxon and Friedman tests, residual analysis and ablations → periodic-review (R, S) inventory simulation (fill-rate based
safety stock, normal and empirical) with assumed, configurable costs.
""")
    rep = a["data_report"]
    c = st.columns(4)
    c[0].metric("Raw rows", f"{rep['cleaning']['raw_rows']:,}")
    c[1].metric("Clean sales lines", f"{rep['cleaning']['clean_rows']:,}")
    c[2].metric("Merchandise SKUs", f"{rep['n_skus_all']:,}")
    c[3].metric("Modelled SKUs", f"{rep['n_skus_selected']:,}")
    st.write("**Cleaning steps (rows removed):**")
    st.dataframe(pd.Series(rep["cleaning"], name="rows").to_frame(), width="stretch")
    o = rep.get("origins", {})
    if "test" in o:
        st.write("**Validation origins (tuning):**", ", ".join(o["validation"].values()))
        st.write("**Test origins (final evaluation):**", ", ".join(o["test"].values()))
    cal = a.get("operating_calendar") or {}
    if cal:
        st.write("**Operating calendar (learned):**", cal)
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
