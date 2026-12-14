"""Page 3: Single Customer Prediction Demo."""

import streamlit as st

from predictlab.app.services.inference_service import get_inference_engine, run_single_prediction


def render_prediction_demo_page() -> None:
    """Render single-record prediction form and output."""
    st.title("Prediction Demo")
    st.markdown(
        "Enter customer account attributes below to obtain a predicted class (`Predicted churn` or "
        "`Predicted no churn` at the standard `0.50` threshold) and the model's raw score."
    )

    try:
        engine = get_inference_engine()
    except Exception as err:
        st.error(f"Failed to load model pipeline: {err}")
        return

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("gender", ["Female", "Male"])
            senior = st.selectbox("SeniorCitizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input("tenure (months)", min_value=0, max_value=120, value=12)
            phone = st.selectbox("PhoneService", ["Yes", "No"])
            multiple = st.selectbox("MultipleLines", ["No", "Yes", "No phone service"])
        with c2:
            internet = st.selectbox("InternetService", ["Fiber optic", "DSL", "No"])
            online_sec = st.selectbox("OnlineSecurity", ["No", "Yes", "No internet service"])
            online_bak = st.selectbox("OnlineBackup", ["No", "Yes", "No internet service"])
            dev_prot = st.selectbox("DeviceProtection", ["No", "Yes", "No internet service"])
            tech_sup = st.selectbox("TechSupport", ["No", "Yes", "No internet service"])
            stream_tv = st.selectbox("StreamingTV", ["No", "Yes", "No internet service"])
            stream_mov = st.selectbox("StreamingMovies", ["No", "Yes", "No internet service"])
        with c3:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("PaperlessBilling", ["Yes", "No"])
            payment = st.selectbox(
                "PaymentMethod",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input("MonthlyCharges", min_value=0.0, max_value=500.0, value=70.0)
            total = st.number_input("TotalCharges", min_value=0.0, max_value=20000.0, value=840.0)

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        record = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bak,
            "DeviceProtection": dev_prot,
            "TechSupport": tech_sup,
            "StreamingTV": stream_tv,
            "StreamingMovies": stream_mov,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
        }
        try:
            res = run_single_prediction(engine, record)
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Class", res.predicted_label)
            r2.metric("Model Score", f"{res.model_score:.4f}")
            r3.metric("Threshold", f"{res.applied_threshold:.2f}")
            st.info(
                "Note: This model score is a statistical pattern-matching output from historical "
                "snapshot data and is **not a guarantee** about an individual customer's future behaviour."
            )
        except Exception as err:
            st.error(f"Prediction failed: {err}")
