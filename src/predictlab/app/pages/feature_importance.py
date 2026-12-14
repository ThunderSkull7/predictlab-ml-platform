"""Page 4: Global Feature Importance."""

import altair as alt
import pandas as pd
import streamlit as st

from predictlab.app.services.data_service import load_permutation_importance


def render_feature_importance_page() -> None:
    """Render top-10 permutation importance and interpretation."""
    st.title("Feature Importance")
    st.markdown(
        "Top 10 raw features ranked by **permutation importance** (drop in PR-AUC when a feature's "
        "values are randomly shuffled on the holdout set)."
    )

    data = load_permutation_importance()
    if not data:
        st.warning("Permutation importance results not found. Run `python scripts/run_experiment.py` first.")
        return

    df = pd.DataFrame(data)
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("importance_mean:Q", title="Mean PR-AUC Drop"),
            y=alt.Y("feature:N", sort="-x", title="Feature"),
            tooltip=["feature", alt.Tooltip("importance_mean:Q", format=".4f"), alt.Tooltip("importance_std:Q", format=".4f")],
        )
        .properties(height=360)
    )
    st.altair_chart(chart, use_container_width=True)

    st.dataframe(
        df.style.format({"importance_mean": "{:.4f}", "importance_std": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "**Interpretation note:** Permutation importance measures how much the model's predictive "
        "score drops when a feature is shuffled. **Importance is not causation** — correlated features "
        "(such as `tenure`, `Contract`, and `TotalCharges`) share predictive signal."
    )
