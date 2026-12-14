"""Main experiment script: 4-model 5-fold CV comparison, selection, and holdout evaluation."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from predictlab.config import get_settings
from predictlab.data.load import load_raw_dataset
from predictlab.preprocessing.pipelines import create_linear_preprocessor, create_tree_preprocessor

RANDOM_STATE = 42


def get_candidates() -> dict[str, tuple[object, object]]:
    """Return the 4 candidate models paired with their leakage-safe preprocessors."""
    return {
        "Dummy (Prior)": (
            create_tree_preprocessor(),
            DummyClassifier(strategy="prior"),
        ),
        "Logistic Regression": (
            create_linear_preprocessor(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "Random Forest": (
            create_tree_preprocessor(),
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "HistGradientBoosting": (
            create_tree_preprocessor(),
            HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def main() -> None:
    settings = get_settings()
    df = load_raw_dataset(settings.raw_data_path)
    manifest = json.loads((settings.splits_dir / "split_manifest.json").read_text(encoding="utf-8"))

    train_ids = set(manifest["train_customer_ids"])
    test_ids = set(manifest["test_customer_ids"])

    df_train = df[df[settings.id_column].isin(train_ids)].copy()
    df_test = df[df[settings.id_column].isin(test_ids)].copy()

    drop_cols = [settings.id_column, settings.target_column]
    X_train = df_train.drop(columns=drop_cols)
    y_train = (df_train[settings.target_column] == settings.positive_class).astype(int).to_numpy()
    X_test = df_test.drop(columns=drop_cols)
    y_test = (df_test[settings.target_column] == settings.positive_class).astype(int).to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidates()

    cv_results = []
    for name, (preprocessor, estimator) in candidates.items():
        fold_metrics = {"pr_auc": [], "roc_auc": [], "f1": [], "precision": [], "recall": []}
        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            pipe = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
            pipe.fit(X_tr, y_tr)
            y_score = pipe.predict_proba(X_val)[:, 1]
            y_pred = (y_score >= 0.50).astype(int)

            fold_metrics["pr_auc"].append(float(average_precision_score(y_val, y_score)))
            fold_metrics["roc_auc"].append(float(roc_auc_score(y_val, y_score)))
            fold_metrics["f1"].append(float(f1_score(y_val, y_pred, zero_division=0)))
            fold_metrics["precision"].append(float(precision_score(y_val, y_pred, zero_division=0)))
            fold_metrics["recall"].append(float(recall_score(y_val, y_pred, zero_division=0)))

        summary = {
            "model_name": name,
            "pr_auc_mean": float(np.mean(fold_metrics["pr_auc"])),
            "pr_auc_std": float(np.std(fold_metrics["pr_auc"])),
            "roc_auc_mean": float(np.mean(fold_metrics["roc_auc"])),
            "roc_auc_std": float(np.std(fold_metrics["roc_auc"])),
            "f1_mean": float(np.mean(fold_metrics["f1"])),
            "precision_mean": float(np.mean(fold_metrics["precision"])),
            "recall_mean": float(np.mean(fold_metrics["recall"])),
        }
        cv_results.append(summary)
        print(
            f"{name:22s} | PR-AUC: {summary['pr_auc_mean']:.4f} +/- {summary['pr_auc_std']:.4f} "
            f"| ROC-AUC: {summary['roc_auc_mean']:.4f} | F1: {summary['f1_mean']:.4f}"
        )

    best = max(cv_results, key=lambda r: r["pr_auc_mean"])
    best_name = best["model_name"]
    print(f"\nSelected model by CV PR-AUC: {best_name} ({best['pr_auc_mean']:.4f})")

    # Fit selected model on full training set
    best_preproc, best_est = get_candidates()[best_name]
    final_pipeline = Pipeline([("preprocessor", best_preproc), ("classifier", best_est)])
    final_pipeline.fit(X_train, y_train)

    # Save fitted pipeline
    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, out_dir / "model.joblib")

    # Evaluate ONCE on protected holdout set
    y_test_score = final_pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_score >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()

    threshold_table = []
    for thr in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        yp = (y_test_score >= thr).astype(int)
        threshold_table.append(
            {
                "threshold": thr,
                "precision": float(precision_score(y_test, yp, zero_division=0)),
                "recall": float(recall_score(y_test, yp, zero_division=0)),
                "f1": float(f1_score(y_test, yp, zero_division=0)),
            }
        )

    holdout_results = {
        "model_name": best_name,
        "threshold": 0.50,
        "n_test": int(len(y_test)),
        "pr_auc": float(average_precision_score(y_test, y_test_score)),
        "roc_auc": float(roc_auc_score(y_test, y_test_score)),
        "f1": float(f1_score(y_test, y_test_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_test_pred)),
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold_tradeoff": threshold_table,
    }
    print(
        f"Holdout ({best_name}, thr=0.50): PR-AUC={holdout_results['pr_auc']:.4f}, "
        f"ROC-AUC={holdout_results['roc_auc']:.4f}, F1={holdout_results['f1']:.4f}, "
        f"Precision={holdout_results['precision']:.4f}, Recall={holdout_results['recall']:.4f}"
    )
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Global permutation importance (top 10 raw features on holdout set).
    # Computed on X_test/y_test AFTER model selection and final fitting so it
    # measures PR-AUC drop on unseen data and never influences model selection.
    # Replace blank TotalCharges (tenure == 0) with 0.0 before shuffling so
    # independent column permutation does not trigger NaN + tenure > 0 validation.
    X_test_perm = X_test.copy()
    X_test_perm["TotalCharges"] = pd.to_numeric(X_test_perm["TotalCharges"], errors="coerce").fillna(0.0)
    perm = permutation_importance(
        final_pipeline,
        X_test_perm,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    top10 = perm_df.head(10).to_dict(orient="records")

    exp_dir = settings.reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "cv_results.json").write_text(json.dumps(cv_results, indent=2), encoding="utf-8")
    (exp_dir / "holdout_results.json").write_text(json.dumps(holdout_results, indent=2), encoding="utf-8")
    (exp_dir / "permutation_importance.json").write_text(json.dumps(top10, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
