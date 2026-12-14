"""Data loading and experiment-result helpers for the Streamlit app."""

import json
from typing import Any

import pandas as pd
import streamlit as st

from predictlab.config import get_settings
from predictlab.data.load import load_raw_dataset


@st.cache_data
def load_eda_dataframe() -> pd.DataFrame:
    """Load raw dataset for EDA charts."""
    settings = get_settings()
    df = load_raw_dataset(settings.raw_data_path).copy()
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"],
    )
    return df


@st.cache_data
def load_cv_results() -> list[dict[str, Any]]:
    """Load 5-fold CV results from reports/experiments/cv_results.json."""
    path = get_settings().reports_dir / "experiments" / "cv_results.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_holdout_results() -> dict[str, Any]:
    """Load holdout evaluation results from reports/experiments/holdout_results.json."""
    path = get_settings().reports_dir / "experiments" / "holdout_results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_permutation_importance() -> list[dict[str, Any]]:
    """Load top-10 permutation importance results."""
    path = get_settings().reports_dir / "experiments" / "permutation_importance.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))
