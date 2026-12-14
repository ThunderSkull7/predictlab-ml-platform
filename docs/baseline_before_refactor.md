# Historical Baseline, Produced Before Simplification

**Label**: Historical baseline, produced before simplification  
**Branch**: `refocus/college-ml-scope` (branched from `main` at `7e8fa35`)  
**Date**: 2026-12-14

## 1. Test Suite & Linter Baseline
- `pytest -q`: **165 passed** in 29.19s
- `ruff check .`: **All checks passed!**

## 2. Dataset & Split Sizes (`data/splits/split_manifest.json`)
- Total samples: **7,043**
- Training set: **5,634** (80%)
- Protected holdout set: **1,409** (20%)
- Feature count (baseline preprocessed): **47**

## 3. Historical 5-Fold Stratified CV Metrics (`reports/experiments/model_benchmarks.json`)
- Dummy (Prior): PR-AUC `0.2654`, ROC-AUC `0.5000`
- Dummy (Most Frequent): PR-AUC `0.2654`, ROC-AUC `0.5000`
- Logistic Regression (L2): PR-AUC `0.6616`, ROC-AUC `0.8462`
- Logistic Regression (L2 Balanced): PR-AUC `0.6599`, ROC-AUC `0.8460`
- Logistic Regression (L1): PR-AUC `0.6619`, ROC-AUC `0.8461`
- Random Forest (Baseline): PR-AUC `0.6079`, ROC-AUC `0.8189`
- Random Forest (Constrained): PR-AUC `0.6642`, ROC-AUC `0.8484`
- Random Forest (Balanced): PR-AUC `0.6598`, ROC-AUC `0.8471`
- Hist Gradient Boosting (Default): PR-AUC `0.6523`, ROC-AUC `0.8418`
- Hist Gradient Boosting (Balanced): PR-AUC `0.6526`, ROC-AUC `0.8417`
- Hist Gradient Boosting (Tuned, `tuned_model_cv_results.json`): PR-AUC `0.6684`, ROC-AUC `0.8495`, F1 `0.5863`, Precision `0.6680`, Recall `0.5231`, Balanced Accuracy `0.7145`, Log Loss `0.4121`, Brier Score `0.1337`

## 4. Historical Holdout Evaluation (`reports/experiments/holdout_evaluation.json`, threshold = 0.50)
- Model: `Hist Gradient Boosting (Tuned)`
- PR-AUC: `0.6617`
- ROC-AUC: `0.8481`
- F1: `0.5812`
- Precision: `0.6566`
- Recall: `0.5214`
- Balanced Accuracy: `0.7114`
- Accuracy: `0.8006`
- Confusion Matrix (n = 1,409): TN `933`, FP `102`, FN `179`, TP `195`
