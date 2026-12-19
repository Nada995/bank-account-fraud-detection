import json
import yaml
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
)

from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    true_positive_rate,
    selection_rate,
)

from fairlearn.postprocessing import ThresholdOptimizer

from src.preprocess import (
    clean_and_engineer_features,
    temporal_split,
)


# ============================================================
# 1. Fairness Metrics
# ============================================================

def calculate_fairness_metrics(
    y_true,
    y_pred,
    sensitive_features,
):

    return {

        "Demographic_Parity_Difference": float(
            demographic_parity_difference(
                y_true,
                y_pred,
                sensitive_features=sensitive_features,
            )
        ),

        "Disparate_Impact_Ratio": float(
            demographic_parity_ratio(
                y_true,
                y_pred,
                sensitive_features=sensitive_features,
            )
        ),

        "Equalized_Odds_Difference": float(
            equalized_odds_difference(
                y_true,
                y_pred,
                sensitive_features=sensitive_features,
            )
        ),
    }


# ============================================================
# 2. Model Performance Metrics
# ============================================================

def calculate_performance_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {

        "Accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "F1_Score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "F2_Score": float(
            fbeta_score(
                y_true,
                y_pred,
                beta=2,
                zero_division=0,
            )
        ),

        "FPR": float(
            fp / max(fp + tn, 1)
        ),

        "True_Positive": int(tp),

        "True_Negative": int(tn),

        "False_Positive": int(fp),

        "False_Negative": int(fn),
    }


# ============================================================
# 3. Subgroup Fairness Analysis
# ============================================================

def audit_sensitive_group(
    y_true,
    y_pred,
    sensitive_features,
    output_path,
):

    metric_frame = MetricFrame(

        metrics={
            "selection_rate": selection_rate,
            "TPR": true_positive_rate,
            "FPR": false_positive_rate,
            "accuracy": accuracy_score,
        },

        y_true=y_true,

        y_pred=y_pred,

        sensitive_features=sensitive_features,
    )

    group_results = metric_frame.by_group.copy()

    # Add subgroup sizes to support interpretation

    counts = pd.Series(
        np.asarray(sensitive_features)
    ).value_counts()

    group_results["sample_count"] = (
        counts.reindex(group_results.index)
    )

    group_results.to_csv(output_path)

    print(group_results.round(4))

    return group_results


# ============================================================
# 4. SHAP Explainability
# ============================================================

def run_shap_analysis(
    model,
    model_name,
    X_val_t,
    X_test_t,
    feature_names,
    sample_size=2000,
    random_state=42,
):

    print("\nGenerating SHAP explanations...")

    rng = np.random.RandomState(
        random_state
    )

    sample_n = min(
        sample_size,
        len(X_test_t),
    )

    sample_indices = rng.choice(
        len(X_test_t),
        size=sample_n,
        replace=False,
    )

    X_shap = pd.DataFrame(
        X_test_t[sample_indices],
        columns=feature_names,
    )

    # Select the appropriate SHAP explainer

    if model_name == "LogisticRegression":

        background_n = min(
            100,
            len(X_val_t),
        )

        background_indices = rng.choice(
            len(X_val_t),
            size=background_n,
            replace=False,
        )

        background = pd.DataFrame(
            X_val_t[background_indices],
            columns=feature_names,
        )

        explainer = shap.LinearExplainer(
            model,
            background,
        )

    else:

        explainer = shap.TreeExplainer(
            model
        )

    shap_values = explainer(X_shap)

    # Handle models that return a SHAP output for each class

    if shap_values.values.ndim == 3:

        shap_values = shap_values[:, :, 1]

    # --------------------------------------------------------
    # Global SHAP summary
    # --------------------------------------------------------

    shap.summary_plot(
        shap_values.values,
        X_shap,
        max_display=20,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        "reports/figures/shap_summary.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Global SHAP feature importance
    # --------------------------------------------------------

    mean_abs_shap = np.abs(
        shap_values.values
    ).mean(axis=0)

    importance_df = pd.DataFrame({

        "feature": feature_names,

        "mean_absolute_shap": mean_abs_shap,

    }).sort_values(

        "mean_absolute_shap",

        ascending=False,
    )

    importance_df.to_csv(

        "reports/shap_feature_importance.csv",

        index=False,
    )

    # --------------------------------------------------------
    # Feature importance chart
    # --------------------------------------------------------

    top_features = importance_df.head(15)

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(

        top_features["feature"][::-1],

        top_features["mean_absolute_shap"][::-1],

        color="#0D9488",
    )

    ax.set_xlabel(
        "Mean Absolute SHAP Value"
    )

    ax.set_title(
        f"{model_name} - Global Feature Importance"
    )

    fig.tight_layout()

    fig.savefig(

        "reports/figures/shap_feature_importance.png",

        dpi=150,

        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Local explanation for a high-risk sample
    # --------------------------------------------------------

    sample_probabilities = model.predict_proba(
        X_shap.to_numpy()
    )[:, 1]

    example_index = int(
        np.argmax(sample_probabilities)
    )

    local_explanation = shap_values[
        example_index
    ]

    shap.plots.waterfall(

        local_explanation,

        max_display=12,

        show=False,
    )

    plt.tight_layout()

    plt.savefig(

        "reports/figures/shap_local_explanation.png",

        dpi=150,

        bbox_inches="tight",
    )

    plt.close()

    # Save local SHAP drivers for GenAI integration

    local_df = pd.DataFrame({

        "feature": feature_names,

        "feature_value": X_shap.iloc[
            example_index
        ].to_numpy(),

        "shap_value": local_explanation.values,
    })

    local_df["absolute_shap"] = (
        local_df["shap_value"].abs()
    )

    local_df = local_df.sort_values(

        "absolute_shap",

        ascending=False,
    )

    local_df.to_csv(

        "reports/local_shap_explanation.csv",

        index=False,
    )

    with open(
        "reports/local_shap_example.json",
        "w",
    ) as f:

        json.dump(
            {
                "model": model_name,
                "fraud_risk_score": float(
                    sample_probabilities[
                        example_index
                    ]
                ),
                "top_drivers": local_df.head(5)[
                    ["feature", "shap_value"]
                ].to_dict(orient="records"),
            },
            f,
            indent=2,
        )

    print("\nTop 10 SHAP Features:")

    print(
        importance_df.head(10).to_string(
            index=False
        )
    )

    print("\nSHAP analysis completed.")


# ============================================================
# 5. Fairness Mitigation Comparison
# ============================================================

def run_fairness_mitigation(

    model,

    X_val_t,

    y_val,

    X_test_t,

    y_test,

    val_age,

    test_age,

    val_pred_original,

    test_pred_original,

    random_state=42,
):

    results = []

    # --------------------------------------------------------
    # Baseline model without mitigation
    # --------------------------------------------------------

    for split_name, y_true, y_pred, groups in [

        (
            "Validation",
            y_val,
            val_pred_original,
            val_age,
        ),

        (
            "Test",
            y_test,
            test_pred_original,
            test_age,
        ),
    ]:

        original_performance = (
            calculate_performance_metrics(
                y_true,
                y_pred,
            )
        )

        original_fairness = (
            calculate_fairness_metrics(
                y_true,
                y_pred,
                groups,
            )
        )

        results.append({

            "Strategy": "Original_Model",

            "Dataset": split_name,

            **original_performance,

            **original_fairness,
        })

    # --------------------------------------------------------
    # Compare two fairness optimization objectives
    # --------------------------------------------------------

    strategies = {

        "Accuracy_Optimizer":
            "accuracy_score",

        "Balanced_Accuracy_Optimizer":
            "balanced_accuracy_score",
    }

    for strategy_name, objective in (
        strategies.items()
    ):

        print("\n" + "-" * 60)

        print(
            f"Testing mitigation: {strategy_name}"
        )

        print("-" * 60)

        mitigator = ThresholdOptimizer(

            estimator=model,

            constraints="equalized_odds",

            objective=objective,

            predict_method="predict_proba",

            prefit=True,
        )

        # Fit mitigation exclusively on validation data

        mitigator.fit(

            X_val_t,

            y_val,

            sensitive_features=val_age,
        )

        val_pred_mitigated = mitigator.predict(

            X_val_t,

            sensitive_features=val_age,

            random_state=random_state,
        )

        test_pred_mitigated = mitigator.predict(

            X_test_t,

            sensitive_features=test_age,

            random_state=random_state,
        )

        # Evaluate each strategy on validation and test

        for split_name, y_true, y_pred, groups in [

            (
                "Validation",
                y_val,
                val_pred_mitigated,
                val_age,
            ),

            (
                "Test",
                y_test,
                test_pred_mitigated,
                test_age,
            ),
        ]:

            performance = (
                calculate_performance_metrics(
                    y_true,
                    y_pred,
                )
            )

            fairness = (
                calculate_fairness_metrics(
                    y_true,
                    y_pred,
                    groups,
                )
            )

            results.append({

                "Strategy": strategy_name,

                "Dataset": split_name,

                **performance,

                **fairness,
            })

            print(f"\nDataset: {split_name}")

            print(
                "Recall: "
                f"{performance['Recall']:.4f}"
            )

            print(
                "FPR: "
                f"{performance['FPR']:.4f}"
            )

            print(
                "Equalized Odds Difference: "
                f"{fairness['Equalized_Odds_Difference']:.4f}"
            )

        audit_sensitive_group(

            y_test,

            test_pred_mitigated,

            test_age,

            (
                "reports/fairness_age_"
                f"{strategy_name}.csv"
            ),
        )

    # --------------------------------------------------------
    # Save comparison results
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(results)

    comparison_df.to_csv(

        "reports/fairness_mitigation_comparison.csv",

        index=False,
    )

    # Display test comparison for reporting

    test_comparison = comparison_df.loc[

        comparison_df["Dataset"] == "Test"

    ].copy()

    print("\nFAIRNESS MITIGATION COMPARISON")

    print(
        test_comparison[
            [
                "Strategy",
                "Balanced_Accuracy",
                "Recall",
                "FPR",
                "F2_Score",
                "Disparate_Impact_Ratio",
                "Equalized_Odds_Difference",
            ]
        ].round(4).to_string(index=False)
    )

    # --------------------------------------------------------
    # Fairness and performance comparison chart
    # --------------------------------------------------------

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(15, 6),
    )

    plot_labels = [

        "Original",

        "Accuracy",

        "Balanced Accuracy",
    ]

    colors = [

        "#64748B",

        "#F59E0B",

        "#0D9488",
    ]

    axes[0].bar(

        plot_labels,

        test_comparison["Equalized_Odds_Difference"],

        color=colors,
    )

    axes[0].set_title(
        "Equalized Odds Difference"
    )

    axes[0].set_ylabel(
        "Difference (Lower is Better)"
    )

    axes[1].bar(

        plot_labels,

        test_comparison["Recall"],

        color=colors,
    )

    axes[1].set_title(
        "Fraud Detection Recall"
    )

    axes[1].set_ylabel(
        "Recall (Higher is Better)"
    )

    for ax in axes:

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.set_ylim(0, 1)

        ax.tick_params(
            axis="x",
            labelrotation=15,
        )

        for container in ax.containers:

            ax.bar_label(

                container,

                fmt="%.3f",

                padding=3,
            )

    fig.suptitle(

        "Fairness–Utility Trade-off",

        fontsize=16,

        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(

        "reports/figures/fairness_mitigation_comparison.png",

        dpi=150,

        bbox_inches="tight",
    )

    plt.close(fig)

    return comparison_df


# ============================================================
# 6. Main Explainability and Fairness Pipeline
# ============================================================

def main():

    print("=" * 70)

    print("BANK ACCOUNT FRAUD DETECTION")

    print("SHAP Explainability and Responsible AI Audit")

    print("=" * 70)

    # --------------------------------------------------------
    # Load project configuration
    # --------------------------------------------------------

    with open("configs/config.yaml") as f:

        cfg = yaml.safe_load(f)

    Path("reports/figures").mkdir(

        parents=True,

        exist_ok=True,
    )

    random_state = cfg["modeling"]["random_state"]

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\n[1/6] Loading dataset...")

    df = pd.read_csv(
        cfg["data"]["raw_path"]
    )

    df = clean_and_engineer_features(df)

    _, val_df, test_df = temporal_split(

        df,

        cfg,
    )

    target_col = cfg["data"]["target_col"]

    time_col = cfg["data"]["time_col"]

    drop_cols = [

        target_col,

        time_col,
    ]

    X_val = val_df.drop(
        columns=drop_cols
    )

    y_val = val_df[target_col]

    X_test = test_df.drop(
        columns=drop_cols
    )

    y_test = test_df[target_col]

    # --------------------------------------------------------
    # Load trained preprocessing pipeline and best model
    # --------------------------------------------------------

    print("\n[2/6] Loading model artifacts...")

    preproc = joblib.load(

        "models/preprocessor.joblib"
    )

    metadata_path = Path(

        "models/best_model_meta.json"
    )

    if not metadata_path.exists():

        raise FileNotFoundError(

            "Model metadata not found. "

            "Run python -m src.train_evaluate first."
        )

    with open(metadata_path) as f:

        model_meta = json.load(f)

    best_name = model_meta["best_model"]

    threshold = float(

        model_meta[
            "calibrated_threshold_5pct_fpr"
        ]
    )

    model = joblib.load(

        f"models/{best_name}.joblib"
    )

    print(f"Best Model: {best_name}")

    print(
        f"Validation-Calibrated Threshold: {threshold:.6f}"
    )

    # Transform validation and test data

    X_val_t = preproc.transform(X_val)

    X_test_t = preproc.transform(X_test)

    feature_names = (
        preproc.get_feature_names_out()
    )

    # --------------------------------------------------------
    # Original model predictions
    # Fixed deployment threshold
    # --------------------------------------------------------

    val_prob = model.predict_proba(

        X_val_t

    )[:, 1]

    test_prob = model.predict_proba(

        X_test_t

    )[:, 1]

    val_pred = (

        val_prob >= threshold

    ).astype(int)

    test_pred = (

        test_prob >= threshold

    ).astype(int)

    # --------------------------------------------------------
    # SHAP Analysis
    # --------------------------------------------------------

    print("\n[3/6] Running SHAP analysis...")

    run_shap_analysis(

        model=model,

        model_name=best_name,

        X_val_t=X_val_t,

        X_test_t=X_test_t,

        feature_names=feature_names,

        sample_size=cfg["modeling"][
            "shap_sample_size"
        ],

        random_state=random_state,
    )

    # --------------------------------------------------------
    # Define sensitive groups
    # --------------------------------------------------------

    val_age = np.where(

        val_df["customer_age"] >= 50,

        "Age >= 50",

        "Age < 50",
    )

    test_age = np.where(

        test_df["customer_age"] >= 50,

        "Age >= 50",

        "Age < 50",
    )

    test_employment = (

        test_df["employment_status"]

        .fillna("Unknown")

        .astype(str)

        .to_numpy()
    )

    # --------------------------------------------------------
    # Fairness audit before mitigation
    # --------------------------------------------------------

    print("\n[4/6] Performing baseline fairness audit...")

    print("\nAge Group Fairness:")

    age_results = audit_sensitive_group(

        y_test,

        test_pred,

        test_age,

        "reports/fairness_by_age.csv",
    )

    age_fairness = calculate_fairness_metrics(

        y_test,

        test_pred,

        test_age,
    )

    print("\nAge Fairness Metrics:")

    for metric, value in age_fairness.items():

        print(f"{metric}: {value:.4f}")

    print("\nEmployment Status Fairness:")

    employment_results = audit_sensitive_group(

        y_test,

        test_pred,

        test_employment,

        "reports/fairness_by_employment_status.csv",
    )

    employment_fairness = (
        calculate_fairness_metrics(

            y_test,

            test_pred,

            test_employment,
        )
    )

    print("\nEmployment Fairness Metrics:")

    for metric, value in (
        employment_fairness.items()
    ):

        print(f"{metric}: {value:.4f}")

    # Save combined baseline fairness summary

    baseline_summary = pd.DataFrame([

        {

            "Sensitive_Feature": "Customer_Age",

            **age_fairness,
        },

        {

            "Sensitive_Feature": "Employment_Status",

            **employment_fairness,
        },
    ])

    baseline_summary.to_csv(

        "reports/fairness_baseline_summary.csv",

        index=False,
    )

    # --------------------------------------------------------
    # Age fairness visualization
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    age_results[

        ["TPR", "FPR", "selection_rate"]

    ].plot(

        kind="bar",

        ax=ax,

        color=[
            "#0D9488",
            "#EF4444",
            "#6366F1",
        ],

        rot=0,
    )

    ax.set_title(

        "Fairness Audit by Customer Age",

        fontweight="bold",
    )

    ax.set_ylabel("Rate")

    ax.set_xlabel("Age Group")

    ax.set_ylim(0, 1)

    ax.legend(

        [
            "True Positive Rate",
            "False Positive Rate",
            "Selection Rate",
        ]
    )

    fig.tight_layout()

    fig.savefig(

        "reports/figures/fairness_age_groups.png",

        dpi=150,

        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Employment fairness visualization
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    employment_results[

        ["TPR", "FPR"]

    ].plot(

        kind="bar",

        ax=ax,

        color=[
            "#0D9488",
            "#EF4444",
        ],

        rot=0,
    )

    ax.set_title(

        "Fairness Audit by Employment Status",

        fontweight="bold",
    )

    ax.set_ylabel("Rate")

    ax.set_xlabel("Employment Category")

    ax.set_ylim(0, 1)

    fig.tight_layout()

    fig.savefig(

        "reports/figures/fairness_employment_status.png",

        dpi=150,

        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Compare fairness mitigation strategies
    # --------------------------------------------------------

    print("\n[5/6] Comparing fairness mitigation strategies...")

    comparison_df = run_fairness_mitigation(

        model=model,

        X_val_t=X_val_t,

        y_val=y_val,

        X_test_t=X_test_t,

        y_test=y_test,

        val_age=val_age,

        test_age=test_age,

        val_pred_original=val_pred,

        test_pred_original=test_pred,

        random_state=random_state,
    )

    # --------------------------------------------------------
    # Save Responsible AI audit metadata
    # --------------------------------------------------------

    print("\n[6/6] Saving Responsible AI audit results...")

    audit_summary = {

        "model": best_name,

        "deployment_threshold": threshold,

        "threshold_source": "validation_set",

        "test_rows": len(y_test),

        "test_fraud_rate": float(
            y_test.mean()
        ),

        "baseline_performance":
            calculate_performance_metrics(
                y_test,
                test_pred,
            ),

        "age_fairness":
            age_fairness,

        "employment_fairness":
            employment_fairness,

        "mitigation_strategies":
            comparison_df.to_dict(
                orient="records"
            ),

        "important_limitations": [

            "Fairness metrics may be unstable for small groups.",

            "Selection rate refers to fraud flags, not approvals.",

            "Improving fairness does not guarantee useful fraud recall.",

            "Disparate impact is a screening indicator, not proof of discrimination.",

            "The synthetic dataset may not represent real banking populations.",

            "Mitigation strategies require additional validation before deployment.",

            "SHAP explanations describe model behavior and do not establish causality.",

            "Weighted classifier scores are not necessarily calibrated fraud probabilities.",
        ],
    }

    with open(

        "reports/responsible_ai_audit.json",

        "w",

    ) as f:

        json.dump(

            audit_summary,

            f,

            indent=2,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("RESPONSIBLE AI AUDIT COMPLETED")

    print("=" * 70)

    print(f"Model: {best_name}")

    print(f"Threshold: {threshold:.6f}")

    print("\nGenerated outputs:")

    print("- SHAP global explanations")

    print("- SHAP local explanations")

    print("- Age fairness audit")

    print("- Employment status fairness audit")

    print("- Fairness mitigation comparison")

    print("- Responsible AI audit metadata")

    print("\nResults saved in: reports/")

    print("Figures saved in: reports/figures/")

    print("=" * 70)


if __name__ == "__main__":

    main()
