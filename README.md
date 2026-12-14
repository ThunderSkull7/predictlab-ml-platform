# Customer Churn Prediction using Machine Learning

> **Project Question:** How accurately can common ML algorithms predict customer churn from historical customer-account data, and which features are associated with the predictions?

---

## 1. Problem Statement

This project investigates retrospective binary classification of customer churn (`Churn` = `Yes` vs `No`) from an observational customer-account snapshot. Using leakage-safe scikit-learn pipelines, we compare four standard machine learning algorithms under 5-fold stratified cross-validation, select the best-performing model by CV PR-AUC, evaluate it once on a protected holdout set, and inspect global permutation feature importance.

---

## 2. Dataset Source & Description

- **Source:** IBM Sample Data Sets — Telco Customer Churn (`data/raw/Telco-Customer-Churn.csv`, 7,043 records, 19 raw predictors + `customerID` + target `Churn`).
- **Framing:** Observational cross-sectional snapshot of customer accounts at a single point in time.
- **Class Distribution:** 1,869 churned (`26.54%`) and 5,174 retained (`73.46%`).
- **Train / Holdout Split:** Stratified 80/20 split (`5,634` training records, `1,409` protected holdout records) recorded in `data/splits/split_manifest.json`.

---

## 3. Cleaning & Preprocessing

- **`customerID` exclusion:** Dropped prior to modelling so identifiers cannot leak into features.
- **`TotalCharges` blank-string fix:** 11 rows in the raw CSV contain whitespace-only `TotalCharges` values, all occurring at `tenure == 0`. Inside the `Pipeline`, `TelcoCleaner` coerces `TotalCharges` to numeric and imputes `0.0` for `tenure == 0` (raising an error if `TotalCharges` is missing when `tenure > 0`).
- **Leakage-safe `Pipeline`:** Imputers, `StandardScaler` (for Logistic Regression), and `OneHotEncoder(handle_unknown="ignore")` are fitted **only** on training folds inside `sklearn.pipeline.Pipeline`.
- **Feature set:** 47 baseline preprocessed features. In the standalone ablation (`scripts/run_phase4_experiments.py`, using default `HistGradientBoostingClassifier`, CV PR-AUC `0.6523` vs `0.6663` in the main experiment's fixed-hyperparameter HGB), the 52-feature set (`0.6444`) showed no improvement (`Δ = -0.0079` PR-AUC, within one CV standard deviation), so the simpler 47-feature set was kept.

---

## 4. Exploratory Data Analysis (EDA) Findings

- **Contract type:** Month-to-month accounts exhibit much higher churn than one-year or two-year contracts.
- **Tenure:** Churn is concentrated in shorter-tenure accounts (`0–12` months) and declines with longer tenure.
- **Monthly charges:** Churned accounts tend to have higher `MonthlyCharges` than retained accounts.
- **Service type:** `Fiber optic` internet and `Electronic check` payment method are associated with higher observed churn rates in this snapshot.

---

## 5. Models Compared

Four candidate models were evaluated using the same 5-fold stratified cross-validation protocol (`random_state=42`):

1. **Dummy (Prior)** — `DummyClassifier(strategy="prior")` baseline
2. **Logistic Regression** — `LogisticRegression(max_iter=1000, random_state=42)` with `StandardScaler` + one-hot encoding
3. **Random Forest** — `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42)`
4. **HistGradientBoosting** — `HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=42)`

---

## 6. Evaluation Methodology & Actual Rerun Results

Models were compared on the training set (`n = 5,634`) using 5-fold stratified CV (`scripts/run_experiment.py`). The primary selection metric is **PR-AUC** (Average Precision).

### 5-Fold Stratified CV Results (Training Set)

| Model | PR-AUC (mean ± std) | ROC-AUC (mean ± std) | F1 (thr = 0.50) | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Dummy (Prior) | 0.2654 ± 0.0001 | 0.5000 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.6609 ± 0.0174 | 0.8460 ± 0.0124 | 0.6004 | 0.6619 | 0.5498 |
| Random Forest | 0.6627 ± 0.0230 | 0.8476 ± 0.0135 | 0.5737 | 0.6744 | 0.4997 |
| **HistGradientBoosting** | **0.6663 ± 0.0172** | **0.8463 ± 0.0123** | **0.5810** | **0.6666** | **0.5157** |

HistGradientBoosting (`0.6663 ± 0.0172`) was selected by the declared rule (highest mean CV PR-AUC). However, Logistic Regression (`0.6609 ± 0.0174`), Random Forest (`0.6627 ± 0.0230`), and HistGradientBoosting (`0.6663 ± 0.0172`) are all within one CV standard deviation of each other, so HistGradientBoosting is **not** shown to be statistically significantly better than the other two models.

### Why Numbers Changed Since Baseline

Compared to the pre-refactor historical baseline (`docs/baseline_before_refactor.md`), the seed (`42`), 5-fold stratified CV protocol, 80/20 split, and 47-feature preprocessing are unchanged. The small differences in CV PR-AUC (e.g., Logistic Regression `0.6616` → `0.6609`; Random Forest `0.6079` baseline / `0.6642` constrained → `0.6627`; HistGradientBoosting `0.6684` tuned → `0.6663`) reflect the fixed hyperparameters in `scripts/run_experiment.py` (lines 35–65, fixed hyperparameters, not tuned in this project; origin of the values predates the refactor) and the removal of nested tuning and calibration layers. Earlier pre-refactor README figures (`LR 0.6558`, `RF 0.6421`) could not be traced to a specific configuration in the current repository artifacts.

### Protected Holdout Evaluation (Evaluated Once, `n = 1,409`, threshold = `0.50`)

- **Selected Model:** `HistGradientBoosting`
- **PR-AUC:** `0.6613`
- **ROC-AUC:** `0.8448`
- **F1-Score:** `0.5801`
- **Precision:** `0.6667`
- **Recall:** `0.5134`
- **Confusion Matrix:** `TN = 939`, `FP = 96`, `FN = 182`, `TP = 192`

---

## 7. Feature Importance

Top 10 raw features by permutation importance (mean drop in holdout PR-AUC over 10 repeats, `random_state=42`). Permutation importance is computed on the **holdout set (`X_test`, `y_test`)** *after* model selection and final fitting so that it measures PR-AUC degradation on unseen data and **never influences model selection**:

| Rank | Feature | Mean PR-AUC Drop | Std |
|---:|---|---:|---:|
| 1 | `Contract` | 0.1189 | 0.0237 |
| 2 | `tenure` | 0.1048 | 0.0131 |
| 3 | `TotalCharges` | 0.0451 | 0.0075 |
| 4 | `InternetService` | 0.0285 | 0.0092 |
| 5 | `MonthlyCharges` | 0.0188 | 0.0095 |
| 6 | `TechSupport` | 0.0179 | 0.0058 |
| 7 | `OnlineSecurity` | 0.0156 | 0.0096 |
| 8 | `PaperlessBilling` | 0.0067 | 0.0071 |
| 9 | `MultipleLines` | 0.0038 | 0.0063 |
| 10 | `OnlineBackup` | 0.0032 | 0.0024 |

**Importance is not causation:** permutation importance measures how much the model's predictive score drops when a feature is shuffled; correlated features (such as `tenure`, `Contract`, and `TotalCharges`) share predictive signal.

---

## 8. Limitations

- The data is an **observational snapshot**, not time-series or longitudinal data.
- Predictions **do not estimate time-to-churn** or survival probabilities.
- Patterns observed here **may not generalise** to other telecom providers or time periods.
- **Feature importance is not causation.**
- A model score is **not a guarantee for an individual** customer.
- The `0.50` classification threshold is a **modelling choice**, not a validated intervention policy.

---

## 9. Installation & Usage

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install -e ".[dev]"

# Run the 4-model CV + holdout experiment
python scripts/run_experiment.py

# Launch the 4-page Streamlit app
streamlit run app.py

# Run tests and linter
pytest -q
ruff check .
```
