"""Unit tests for global permutation importance."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from predictlab.explainability.global_importance import compute_training_permutation_importance


def test_training_permutation_importance() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
    y = (X["a"] > 0).astype(int).to_numpy()
    pipe = Pipeline([("clf", DummyClassifier(strategy="prior"))])
    pipe.fit(X, y)
    res, df_imp = compute_training_permutation_importance(pipe, X, y, n_repeats=2, random_state=42)
    assert len(df_imp) == 2
