"""Page 1: Dataset & Exploratory Data Analysis."""

import altair as alt
import streamlit as st

from predictlab.app.services.data_service import load_eda_dataframe


def render_dataset_eda_page() -> None:
    """Render dataset summary and key EDA visualizations."""
    st.title("Dataset & Exploratory Data Analysis")
    st.markdown(
        "Exploratory analysis of the **IBM Telco Customer Churn** observational snapshot "
        "(7,043 customer accounts, 19 raw predictors, binary target `Churn`)."
    )

    df = load_eda_dataframe()
    n_total = len(df)
    n_churn = int(df["ChurnFlag"].sum())
    n_retained = n_total - n_churn

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{n_total:,}")
    c2.metric("Churned (Yes)", f"{n_churn:,}", f"{n_churn / n_total * 100:.2f}%")
    c3.metric("Retained (No)", f"{n_retained:,}", f"{n_retained / n_total * 100:.2f}%")
    c4.metric("Raw Predictors", "19")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Distribution")
        churn_counts = df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        chart = (
            alt.Chart(churn_counts)
            .mark_bar()
            .encode(x="Churn:N", y="Count:Q", color="Churn:N", tooltip=["Churn", "Count"])
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

    with col2:
        st.subheader("Churn Rate by Contract Type")
        contract_df = df.groupby("Contract", as_index=False)["ChurnFlag"].mean()
        contract_df["Churn Rate (%)"] = contract_df["ChurnFlag"] * 100
        chart = (
            alt.Chart(contract_df)
            .mark_bar()
            .encode(
                x=alt.X("Contract:N", sort="-y"),
                y="Churn Rate (%):Q",
                tooltip=["Contract", alt.Tooltip("Churn Rate (%):Q", format=".1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Churn Rate by Tenure Group")
        tenure_df = df.groupby("TenureGroup", observed=False, as_index=False)["ChurnFlag"].mean()
        tenure_df["Churn Rate (%)"] = tenure_df["ChurnFlag"] * 100
        chart = (
            alt.Chart(tenure_df)
            .mark_bar()
            .encode(
                x="TenureGroup:N",
                y="Churn Rate (%):Q",
                tooltip=["TenureGroup", alt.Tooltip("Churn Rate (%):Q", format=".1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

    with col4:
        st.subheader("Monthly Charges by Churn Label")
        chart = (
            alt.Chart(df)
            .mark_boxplot()
            .encode(x="Churn:N", y="MonthlyCharges:Q", color="Churn:N")
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

    st.subheader("Churn Rate by Internet Service")
    inet_df = df.groupby("InternetService", as_index=False)["ChurnFlag"].mean()
    inet_df["Churn Rate (%)"] = inet_df["ChurnFlag"] * 100
    chart = (
        alt.Chart(inet_df)
        .mark_bar()
        .encode(
            x=alt.X("InternetService:N", sort="-y"),
            y="Churn Rate (%):Q",
            tooltip=["InternetService", alt.Tooltip("Churn Rate (%):Q", format=".1f")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)
