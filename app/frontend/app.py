"""Streamlit dashboard entry point: ``streamlit run app/frontend/app.py``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Demand Forecasting & Inventory AI", page_icon="📦", layout="wide")

V = Path(__file__).parent / "views"
pages = [
    st.Page(V / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(V / "data_explorer.py", title="Data Explorer", icon=":material/table_chart:"),
    st.Page(V / "forecasting.py", title="Demand Forecasting", icon=":material/insights:"),
    st.Page(V / "evaluation.py", title="Model Evaluation", icon=":material/leaderboard:"),
    st.Page(V / "inventory.py", title="Inventory Optimization", icon=":material/inventory_2:"),
    st.Page(V / "experiments.py", title="Experiment Tracking", icon=":material/science:"),
    st.Page(V / "about.py", title="About / Research", icon=":material/menu_book:"),
]
st.navigation(pages).run()
