"""Cached inference service wrapper for Streamlit."""

from pathlib import Path
from typing import Any

import streamlit as st

from predictlab.inference.engine import InferenceEngine
from predictlab.inference.schemas import SinglePredictionOutput


@st.cache_resource(show_spinner="Loading fitted model pipeline...")
def get_inference_engine(artifact_path: Path | str | None = None) -> InferenceEngine:
    """Load and cache the fitted scikit-learn Pipeline."""
    return InferenceEngine(model_artifact_path=artifact_path)


def run_single_prediction(
    engine: InferenceEngine,
    record: dict[str, Any],
    threshold: float | None = None,
) -> SinglePredictionOutput:
    """Run single-record prediction through the InferenceEngine."""
    return engine.predict_single(record=record, threshold=threshold)
