# Architecture Overview

PredictLab is structured as a leakage-safe machine learning experiment and 4-page Streamlit demonstration for retrospective customer churn classification.

## Pipeline Architecture

```mermaid
flowchart LR
    Raw["IBM Telco CSV (7,043 rows)"] --> Split["Stratified 80/20 Split (5,634 train / 1,409 holdout)"]
    Split --> CV["5-Fold Stratified CV on Training Set"]
    CV --> Pipe["sklearn Pipeline (TelcoCleaner + ColumnTransformer + Classifier)"]
    Pipe --> Select["Select Best by CV PR-AUC (HistGradientBoosting)"]
    Select --> Fit["Fit on Full Training Set -> artifacts/model.joblib"]
    Fit --> Holdout["Single Holdout Evaluation (thr=0.50) + Permutation Importance"]
    Fit --> App["4-Page Streamlit App (app.py)"]
```

## Components
- **`src/predictlab/data/`**: Dataset loading and schema validation.
- **`src/predictlab/preprocessing/`**: `TelcoCleaner` (`TotalCharges` blank-string fix for `tenure == 0`), stratified split manifest, and `ColumnTransformer` pipelines.
- **`scripts/run_experiment.py`**: 4-model 5-fold CV comparison, holdout evaluation, and top-10 permutation importance.
- **`src/predictlab/inference/`**: `InferenceEngine` loading `artifacts/model.joblib` for single-record scoring.
- **`app.py` & `app_pages/`**: 4-page Streamlit UI (`Dataset & EDA`, `Model Comparison`, `Prediction Demo`, `Feature Importance`).
