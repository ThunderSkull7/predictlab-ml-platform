"""Inference engine for loading the fitted churn prediction pipeline."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import ValidationError

from predictlab.config import get_settings
from predictlab.inference.schemas import (
    CustomerInputRecord,
    InferenceValidationError,
    ModelArtifactError,
    SinglePredictionOutput,
)

DEFAULT_THRESHOLD = 0.50


class InferenceEngine:
    """Loads the fitted scikit-learn Pipeline and scores customer records."""

    def __init__(self, model_artifact_path: Path | str | None = None) -> None:
        settings = get_settings()
        self.artifact_path = (
            Path(model_artifact_path)
            if model_artifact_path is not None
            else settings.project_root / "artifacts" / "model.joblib"
        )
        if not self.artifact_path.exists():
            raise ModelArtifactError(f"Model artifact not found at: {self.artifact_path}")
        try:
            self.pipeline = joblib.load(self.artifact_path)
        except Exception as err:
            raise ModelArtifactError(f"Failed to load model artifact: {err}") from err

        self.decision_threshold = DEFAULT_THRESHOLD
        self.model_name = type(self.pipeline.named_steps["classifier"]).__name__

    def predict_single(
        self,
        record: dict[str, Any],
        threshold: float | None = None,
    ) -> SinglePredictionOutput:
        """Validate a single customer record and return predicted class and model score."""
        try:
            validated = CustomerInputRecord(**record)
        except ValidationError as err:
            raise InferenceValidationError(str(err)) from err

        thr = self.decision_threshold if threshold is None else float(threshold)
        df = pd.DataFrame([validated.model_dump()])
        score = float(self.pipeline.predict_proba(df)[0, 1])
        pred_class = int(score >= thr)
        label = "Predicted churn" if pred_class == 1 else "Predicted no churn"

        return SinglePredictionOutput(
            model_score=score,
            predicted_class=pred_class,
            predicted_label=label,
            applied_threshold=thr,
            model_name=self.model_name,
        )
