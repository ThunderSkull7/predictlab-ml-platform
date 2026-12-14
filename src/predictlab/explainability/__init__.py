"""Explainability module providing global permutation importance."""

from predictlab.explainability.global_importance import (
    GlobalImportanceResult,
    compute_training_permutation_importance,
)

__all__ = [
    "GlobalImportanceResult",
    "compute_training_permutation_importance",
]
