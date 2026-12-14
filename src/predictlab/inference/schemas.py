"""Pydantic schemas for single-record churn prediction inference."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InferenceError(Exception):
    """Base exception for inference pipeline errors."""


class ModelArtifactError(InferenceError):
    """Raised when the model artifact is missing or cannot be loaded."""


class InferenceValidationError(InferenceError):
    """Raised when input customer record fails schema validation."""


class CustomerInputRecord(BaseModel):
    """Validated 19 raw predictors for a single customer account."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0.0, le=500.0)
    TotalCharges: float | str = Field(default=0.0)

    @field_validator("TotalCharges")
    @classmethod
    def validate_total_charges(cls, v: float | str) -> float:
        if isinstance(v, str):
            stripped = v.strip()
            if stripped == "":
                return 0.0
            try:
                val = float(stripped)
            except ValueError as err:
                raise ValueError(f"Invalid TotalCharges value: {v!r}") from err
        else:
            val = float(v)
        if val < 0.0:
            raise ValueError("TotalCharges must be non-negative.")
        return val


class SinglePredictionOutput(BaseModel):
    """Prediction output for a single customer record."""

    model_score: float = Field(ge=0.0, le=1.0)
    predicted_class: int = Field(ge=0, le=1)
    predicted_label: Literal["Predicted churn", "Predicted no churn"]
    applied_threshold: float = Field(ge=0.0, le=1.0)
    model_name: str
