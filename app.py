"""Customer Churn Prediction using Machine Learning — Streamlit Application."""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Customer Churn Prediction — ML Project",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown("## Customer Churn Prediction")
    st.caption("IBM Telco Customer Churn Dataset (7,043 records)")
    st.markdown("---")

pages = [
    st.Page("app_pages/dataset_eda.py", title="Dataset & EDA", icon="📊", default=True),
    st.Page("app_pages/model_comparison.py", title="Model Comparison", icon="⚖️"),
    st.Page("app_pages/prediction_demo.py", title="Prediction Demo", icon="👤"),
    st.Page("app_pages/feature_importance.py", title="Feature Importance", icon="🔍"),
]

nav = st.navigation({"Navigation": pages})

with st.sidebar:
    st.markdown("---")
    st.caption("Cross-sectional retrospective classification")
    st.caption("Threshold: 0.50 | Metric: PR-AUC")

nav.run()
