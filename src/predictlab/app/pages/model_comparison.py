"""Page 2: Model Comparison & Holdout Evaluation."""

import pandas as pd
import streamlit as st

from predictlab.app.services.data_service import load_cv_results, load_holdout_results


def render_model_comparison_page() -> None:
    """Render 4-model 5-fold CV comparison and holdout evaluation."""
    st.title("Model Comparison & Evaluation")
    st.markdown(
        "Comparison of four candidate models using **5-fold stratified cross-validation** "
        "on the training set ($n = 5,634$), with selection by **CV PR-AUC** and a single "
        "evaluation on the protected holdout set ($n = 1,409$)."
    )

    cv_results = load_cv_results()
    holdout = load_holdout_results()

    st.subheader("5-Fold Stratified Cross-Validation (Training Set)")
    if cv_results:
        df_cv = pd.DataFrame(cv_results)
        display_df = pd.DataFrame(
            {
                "Model": df_cv["model_name"],
                "PR-AUC (mean ± std)": [
                    f"{r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f}" for r in cv_results
                ],
                "ROC-AUC (mean ± std)": [
                    f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f}" for r in cv_results
                ],
                "F1 (thr=0.50)": [f"{r['f1_mean']:.4f}" for r in cv_results],
                "Precision": [f"{r['precision_mean']:.4f}" for r in cv_results],
                "Recall": [f"{r['recall_mean']:.4f}" for r in cv_results],
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.warning("CV results not found. Run `python scripts/run_experiment.py` first.")

    st.markdown("---")
    st.subheader("Protected Holdout Evaluation (Evaluated Once, Threshold = 0.50)")
    if holdout:
        st.caption(f"Selected model by CV PR-AUC: **{holdout['model_name']}**")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("PR-AUC", f"{holdout['pr_auc']:.4f}")
        m2.metric("ROC-AUC", f"{holdout['roc_auc']:.4f}")
        m3.metric("F1-Score", f"{holdout['f1']:.4f}")
        m4.metric("Precision", f"{holdout['precision']:.4f}")
        m5.metric("Recall", f"{holdout['recall']:.4f}")

        cm = holdout["confusion_matrix"]
        st.markdown("**Confusion Matrix (n = 1,409, threshold = 0.50)**")
        cm_df = pd.DataFrame(
            [
                {"Actual \\ Predicted": "No Churn (0)", "Predicted no churn (0)": cm["tn"], "Predicted churn (1)": cm["fp"]},
                {"Actual \\ Predicted": "Churn (1)", "Predicted no churn (0)": cm["fn"], "Predicted churn (1)": cm["tp"]},
            ]
        )
        st.dataframe(cm_df, use_container_width=True, hide_index=True)

        if "threshold_tradeoff" in holdout:
            st.markdown("**Precision / Recall vs. Threshold (Modelling Trade-off)**")
            st.caption("Shown as a classification trade-off on the holdout scores, not as an intervention policy.")
            thr_df = pd.DataFrame(holdout["threshold_tradeoff"])
            st.dataframe(
                thr_df.style.format({"threshold": "{:.2f}", "precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.warning("Holdout results not found. Run `python scripts/run_experiment.py` first.")
