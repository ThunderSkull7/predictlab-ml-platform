"""Unit tests for the simplified InferenceEngine and Pydantic schemas."""

from pathlib import Path

import pytest

from predictlab.inference.engine import InferenceEngine
from predictlab.inference.schemas import (
    CustomerInputRecord,
    InferenceValidationError,
    ModelArtifactError,
)


def _sample_record() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 6,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": 479.10,
    }


def test_customer_input_record_valid() -> None:
    rec = CustomerInputRecord(**_sample_record())
    assert rec.tenure == 6
    assert rec.TotalCharges == 479.10


def test_customer_input_record_negative_tenure_raises() -> None:
    bad = _sample_record()
    bad["tenure"] = -1
    with pytest.raises(ValueError):
        CustomerInputRecord(**bad)


def test_inference_engine_loads_and_predicts() -> None:
    engine = InferenceEngine()
    out = engine.predict_single(_sample_record())
    assert 0.0 <= out.model_score <= 1.0
    assert out.predicted_class in (0, 1)
    assert out.predicted_label in ("Predicted churn", "Predicted no churn")
    assert out.applied_threshold == 0.50


def test_inference_engine_missing_artifact_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelArtifactError):
        InferenceEngine(model_artifact_path=tmp_path / "missing.joblib")


def test_inference_engine_invalid_record_raises() -> None:
    engine = InferenceEngine()
    bad = _sample_record()
    bad["Contract"] = "Invalid"
    with pytest.raises(InferenceValidationError):
        engine.predict_single(bad)
