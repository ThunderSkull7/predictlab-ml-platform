"""Unit tests for simplified Streamlit app services."""

from predictlab.app.services.data_service import (
    load_cv_results,
    load_eda_dataframe,
    load_holdout_results,
    load_permutation_importance,
)
from predictlab.app.services.inference_service import get_inference_engine, run_single_prediction


def test_data_service_loaders() -> None:
    df = load_eda_dataframe()
    assert len(df) == 7043
    assert "ChurnFlag" in df.columns

    cv = load_cv_results()
    assert len(cv) == 4

    holdout = load_holdout_results()
    assert holdout["n_test"] == 1409

    perm = load_permutation_importance()
    assert len(perm) == 10


def test_inference_service_single_prediction() -> None:
    engine = get_inference_engine()
    rec = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 65.0,
        "TotalCharges": 3900.0,
    }
    out = run_single_prediction(engine, rec)
    assert 0.0 <= out.model_score <= 1.0
    assert out.applied_threshold == 0.50
