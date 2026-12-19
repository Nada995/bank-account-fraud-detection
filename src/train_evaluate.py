import json
import yaml
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    fbeta_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.preprocess import (
    clean_and_engineer_features,
    temporal_split,
    build_preprocessor,
    run_feature_selection_and_pca,
)


# ============================================================
# 1. Validation Threshold Selection
# ============================================================

def recall_at_fpr(y_true, y_prob, target_fpr=0.05):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_prob,
        drop_intermediate=False,
    )

    valid_indices = np.where(fpr <= target_fpr)[0]

    idx = valid_indices[np.argmax(tpr[valid_indices])]

    threshold = float(thresholds[idx])

    if not np.isfinite(threshold):
        threshold = float(
            np.nextafter(np.max(y_prob), np.inf)
        )

    return float(tpr[idx]), threshold


# ============================================================
# 2. Business Impact Calculation
# ============================================================

def compute_business_kpi(
    df_test,
    y_true,
    y_prob,
    threshold,
    review_cost=25.0,
    loss_multiplier=1.0,
):

    y_true = np.asarray(y_true)
    y_pred = (y_prob >= threshold).astype(int)

    tp_mask = (y_true == 1) & (y_pred == 1)
    fp_mask = (y_true == 0) & (y_pred == 1)

    fraud_saved = (
        df_test["proposed_credit_limit"]
        .to_numpy()[tp_mask]
        .sum()
        * loss_multiplier
    )

    friction_cost = fp_mask.sum() * review_cost

    net_savings = fraud_saved - friction_cost

    return {
        "gross_fraud_savings": float(fraud_saved),
        "false_positive_cost": float(friction_cost),
        "net_fraud_savings": float(net_savings),
    }


# ============================================================
# 3. Classification Performance
# ============================================================

def evaluate_predictions(y_true, y_prob, threshold):

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    actual_fpr = fp / max(fp + tn, 1)

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f2": float(
            fbeta_score(
                y_true,
                y_pred,
                beta=2,
                zero_division=0,
            )
        ),
        "fpr": float(actual_fpr),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
    }


# ============================================================
# 4. Main Training Pipeline
# ============================================================

def main():

    print("=" * 70)
    print("BANK ACCOUNT FRAUD DETECTION")
    print("Machine Learning Training and Evaluation Pipeline")
    print("=" * 70)

    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    Path("models").mkdir(exist_ok=True)

    Path("reports/figures").mkdir(
        parents=True,
        exist_ok=True,
    )

    target_fpr = cfg["business"]["target_fpr"]
    review_cost = cfg["business"]["manual_review_cost"]

    loss_multiplier = cfg["business"].get(
        "avg_fraud_loss_multiplier",
        1.0,
    )

    rs = cfg["modeling"]["random_state"]

    # --------------------------------------------------------
    # Load and preprocess dataset
    # --------------------------------------------------------

    print("\n[1/7] Loading dataset...")

    df = pd.read_csv(cfg["data"]["raw_path"])

    print(f"Original dataset shape: {df.shape}")

    df = clean_and_engineer_features(df)

    print(f"Processed dataset shape: {df.shape}")

    # --------------------------------------------------------
    # Temporal data splitting
    # --------------------------------------------------------

    print("\n[2/7] Creating temporal splits...")

    train_df, val_df, test_df = temporal_split(
        df,
        cfg,
    )

    target_col = cfg["data"]["target_col"]
    time_col = cfg["data"]["time_col"]

    drop_cols = [target_col, time_col]

    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col]

    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df[target_col]

    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[target_col]

    for split_name, labels in [
        ("Training", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:

        if labels.nunique() != 2:
            raise ValueError(
                f"{split_name} must contain both classes."
            )

        print(
            f"{split_name}: "
            f"{len(labels):,} rows | "
            f"Fraud rate: {labels.mean():.4%}"
        )

    # --------------------------------------------------------
    # Preprocessing
    # Fit exclusively on training data
    # --------------------------------------------------------

    print("\n[3/7] Fitting preprocessing pipeline...")

    preproc = build_preprocessor(X_train)

    X_train_t = preproc.fit_transform(X_train)
    X_val_t = preproc.transform(X_val)
    X_test_t = preproc.transform(X_test)

    feature_names = preproc.get_feature_names_out()

    print(
        f"Transformed features: {len(feature_names)}"
    )

    joblib.dump(
        preproc,
        "models/preprocessor.joblib",
    )

    # --------------------------------------------------------
    # Feature selection and dimensionality reduction
    # --------------------------------------------------------

    print("\n[4/7] Running feature analysis and PCA...")

    run_feature_selection_and_pca(
        X_train_t,
        y_train,
        feature_names,
    )

    # --------------------------------------------------------
    # Class imbalance handling
    # --------------------------------------------------------

    pos_weight = (
        (y_train == 0).sum()
        / max((y_train == 1).sum(), 1)
    )

    print(f"Positive class weight: {pos_weight:.4f}")

    # --------------------------------------------------------
    # Model configuration
    # --------------------------------------------------------

    models = {

        "LogisticRegression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            C=0.5,
            random_state=rs,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=rs,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=rs,
            n_jobs=-1,
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=rs,
            n_jobs=-1,
        ),
    }

    results = []

    best_name = None
    best_val_prauc = -1.0
    best_val_thresh = 0.5
    best_result = None

    # Separate figure for model comparison

    pr_fig, pr_ax = plt.subplots(figsize=(10, 7))

    colors = {
        "LogisticRegression": "#64748B",
        "RandomForest": "#F59E0B",
        "XGBoost": "#0D9488",
        "LightGBM": "#6366F1",
    }

    # --------------------------------------------------------
    # Model training
    # --------------------------------------------------------

    print("\n[5/7] Training and evaluating models...")

    for name, model in models.items():

        print("\n" + "-" * 60)
        print(f"Training model: {name}")
        print("-" * 60)

        # Random Forest training subsample

        if name == "RandomForest":

            sub_n = min(
                cfg["modeling"][
                    "use_train_subsample_for_rf"
                ],
                len(y_train),
            )

            rng = np.random.RandomState(rs)

            idx = rng.choice(
                len(y_train),
                size=sub_n,
                replace=False,
            )

            model.fit(
                X_train_t[idx],
                y_train.iloc[idx],
            )

        else:

            model.fit(
                X_train_t,
                y_train,
            )

        # ----------------------------------------------------
        # Generate validation and test predictions
        # ----------------------------------------------------

        val_prob = model.predict_proba(
            X_val_t
        )[:, 1]

        test_prob = model.predict_proba(
            X_test_t
        )[:, 1]

        # ----------------------------------------------------
        # Threshold calibration using validation data ONLY
        # ----------------------------------------------------

        val_prauc = average_precision_score(
            y_val,
            val_prob,
        )

        _, val_thresh = recall_at_fpr(
            y_val,
            val_prob,
            target_fpr,
        )

        val_metrics = evaluate_predictions(
            y_val,
            val_prob,
            val_thresh,
        )

        # ----------------------------------------------------
        # Out-of-time test evaluation
        # Fixed validation threshold — no test calibration
        # ----------------------------------------------------

        test_prauc = average_precision_score(
            y_test,
            test_prob,
        )

        test_roc = roc_auc_score(
            y_test,
            test_prob,
        )

        test_metrics = evaluate_predictions(
            y_test,
            test_prob,
            val_thresh,
        )

        # Retrospective benchmark for model comparison only.
        # This threshold is NOT used for deployment or savings.

        benchmark_recall, benchmark_threshold = recall_at_fpr(
            y_test,
            test_prob,
            target_fpr,
        )

        benchmark_metrics = evaluate_predictions(
            y_test,
            test_prob,
            benchmark_threshold,
        )

        # ----------------------------------------------------
        # Estimated financial impact
        # Based on validation-calibrated threshold
        # ----------------------------------------------------

        financial_metrics = compute_business_kpi(
            df_test=test_df,
            y_true=y_test.to_numpy(),
            y_prob=test_prob,
            threshold=val_thresh,
            review_cost=review_cost,
            loss_multiplier=loss_multiplier,
        )

        # ----------------------------------------------------
        # Precision-Recall curve
        # ----------------------------------------------------

        precision, recall, _ = precision_recall_curve(
            y_test,
            test_prob,
        )

        pr_ax.plot(
            recall,
            precision,
            linewidth=2,
            color=colors.get(name),
            label=f"{name} (AP={test_prauc:.4f})",
        )

        # ----------------------------------------------------
        # Confusion Matrix
        # ----------------------------------------------------

        test_pred = (
            test_prob >= val_thresh
        ).astype(int)

        cm = confusion_matrix(
            y_test,
            test_pred,
            labels=[0, 1],
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[
                "Legitimate",
                "Fraud",
            ],
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d",
            colorbar=False,
        )

        ax.set_title(
            f"{name} - Out-of-Time Confusion Matrix"
        )

        fig.tight_layout()

        fig.savefig(
            f"reports/figures/confusion_matrix_{name}.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

        # ----------------------------------------------------
        # Store model results
        # ----------------------------------------------------

        result = {

            "model": name,

            # Ranking performance

            "val_pr_auc": round(val_prauc, 4),

            "test_pr_auc": round(test_prauc, 4),

            "test_roc_auc": round(test_roc, 4),

            # Threshold calibration

            "validation_threshold": val_thresh,

            "validation_fpr": round(
                val_metrics["fpr"],
                4,
            ),

            "validation_recall": round(
                val_metrics["recall"],
                4,
            ),

            # Operational test metrics

            "deployment_test_accuracy": round(
                test_metrics["accuracy"],
                4,
            ),

            "deployment_test_precision": round(
                test_metrics["precision"],
                4,
            ),

            "deployment_test_recall": round(
                test_metrics["recall"],
                4,
            ),

            "deployment_test_f1": round(
                test_metrics["f1"],
                4,
            ),

            "deployment_test_f2": round(
                test_metrics["f2"],
                4,
            ),

            "deployment_test_fpr": round(
                test_metrics["fpr"],
                4,
            ),

            # Confusion matrix values

            "true_positive": test_metrics[
                "true_positive"
            ],

            "true_negative": test_metrics[
                "true_negative"
            ],

            "false_positive": test_metrics[
                "false_positive"
            ],

            "false_negative": test_metrics[
                "false_negative"
            ],

            # Diagnostic test benchmarks only
            # Not deployment operating points

            "recall_at_5pct_fpr": round(
                benchmark_recall,
                4,
            ),

            "f2_at_5pct_fpr": round(
                benchmark_metrics["f2"],
                4,
            ),

            "threshold_5pct_fpr": benchmark_threshold,

            # Estimated business impact

            "gross_fraud_savings_usd": round(
                financial_metrics[
                    "gross_fraud_savings"
                ],
                2,
            ),

            "false_positive_cost_usd": round(
                financial_metrics[
                    "false_positive_cost"
                ],
                2,
            ),

            "net_fraud_savings_usd": round(
                financial_metrics[
                    "net_fraud_savings"
                ],
                2,
            ),
        }

        results.append(result)

        # Save trained model

        joblib.dump(
            model,
            f"models/{name}.joblib",
        )

        # ----------------------------------------------------
        # Best model selection
        # Validation PR-AUC ONLY
        # ----------------------------------------------------

        if val_prauc > best_val_prauc:

            best_val_prauc = val_prauc
            best_name = name
            best_val_thresh = val_thresh
            best_result = result.copy()

        # Print current model results

        print(f"Validation AP: {val_prauc:.4f}")
        print(f"Test AP: {test_prauc:.4f}")
        print(f"Test ROC-AUC: {test_roc:.4f}")
        print(f"Validation Threshold: {val_thresh:.6f}")
        print(f"Test Recall: {test_metrics['recall']:.2%}")
        print(f"Test Precision: {test_metrics['precision']:.2%}")
        print(f"Test FPR: {test_metrics['fpr']:.2%}")
        print(f"Test F2: {test_metrics['f2']:.4f}")

        print(
            "Estimated Net Fraud Savings: "
            f"${financial_metrics['net_fraud_savings']:,.2f}"
        )

    # --------------------------------------------------------
    # Save Precision-Recall comparison
    # --------------------------------------------------------

    print("\n[6/7] Generating comparison reports...")

    pr_ax.axhline(
        y=y_test.mean(),
        color="#94A3B8",
        linestyle="--",
        label="Random baseline",
    )

    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")

    pr_ax.set_title(
        "Out-of-Time Precision-Recall Curves"
    )

    pr_ax.legend()
    pr_ax.grid(alpha=0.2)

    pr_fig.tight_layout()

    pr_fig.savefig(
        "reports/figures/pr_curve.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(pr_fig)

    # --------------------------------------------------------
    # Save model comparison results
    # --------------------------------------------------------

    res_df = pd.DataFrame(results).sort_values(
        "val_pr_auc",
        ascending=False,
    )

    res_df.to_csv(
        "models/model_comparison.csv",
        index=False,
    )

    # Additional report copy

    res_df.to_csv(
        "reports/model_performance_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save best model metadata
    # --------------------------------------------------------

    print("\n[7/7] Saving best model configuration...")

    best_model_meta = {

        "best_model": best_name,

        "selection_metric": "validation_average_precision",

        "val_pr_auc": round(
            best_val_prauc,
            4,
        ),

        "calibrated_threshold_5pct_fpr": best_val_thresh,

        "threshold_source": "validation_set",

        "target_fpr": target_fpr,

        "random_state": rs,

        "number_of_features": len(feature_names),

        "training_rows": len(y_train),

        "validation_rows": len(y_val),

        "test_rows": len(y_test),

        "test_metrics": best_result,

        "business_assumptions": {
            "manual_review_cost_usd": review_cost,
            "fraud_loss_multiplier": loss_multiplier,
            "review_cost_scope": "false_positives_only",
            "financial_results": "simulation_estimates",
        },
    }

    with open(
        "models/best_model_meta.json",
        "w",
    ) as f:

        json.dump(
            best_model_meta,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("FINAL MODEL COMPARISON")

    print("=" * 70)

    summary_cols = [
        "model",
        "val_pr_auc",
        "test_pr_auc",
        "test_roc_auc",
        "deployment_test_recall",
        "deployment_test_precision",
        "deployment_test_fpr",
        "deployment_test_f2",
        "net_fraud_savings_usd",
    ]

    print(
        res_df[summary_cols].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)

    print(f"BEST MODEL: {best_name}")

    print(
        f"Validation PR-AUC: "
        f"{best_val_prauc:.4f}"
    )

    print(
        f"Deployment Threshold: "
        f"{best_val_thresh:.6f}"
    )

    print(
        f"Actual Test FPR: "
        f"{best_result['deployment_test_fpr']:.2%}"
    )

    if (
        best_result["deployment_test_fpr"]
        > target_fpr
    ):

        print(
            "WARNING: The observed test FPR exceeds "
            "the validation target."
        )

        print(
            "Monitoring and future recalibration "
            "are recommended."
        )

    print("\nTraining completed successfully.")

    print("Models saved in: models/")
    print("Reports saved in: reports/")
    print("Figures saved in: reports/figures/")

    print("=" * 70)


if __name__ == "__main__":
    main()
