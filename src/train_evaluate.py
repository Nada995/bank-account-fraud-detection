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
)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.preprocess import (
    clean_and_engineer_features,
    temporal_split,
    build_preprocessor,
    run_feature_selection_and_pca,
)


def recall_at_fpr(y_true, y_prob, target_fpr=0.05):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    idx = np.where(fpr <= target_fpr)[0][-1]
    return float(tpr[idx]), float(thresholds[idx])


def compute_business_kpi(df_test, y_true, y_prob, threshold, review_cost=25.0):
    y_pred = (y_prob >= threshold).astype(int)
    tp_mask = (y_true == 1) & (y_pred == 1)
    fp_mask = (y_true == 0) & (y_pred == 1)
    fraud_saved = df_test.loc[tp_mask, "proposed_credit_limit"].sum()
    friction_cost = fp_mask.sum() * review_cost
    return float(fraud_saved - friction_cost)


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    Path("models").mkdir(exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg["data"]["raw_path"])
    df = clean_and_engineer_features(df)
    train_df, val_df, test_df = temporal_split(df, cfg)

    drop_cols = [cfg["data"]["target_col"], cfg["data"]["time_col"]]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[cfg["data"]["target_col"]]
    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df[cfg["data"]["target_col"]]
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[cfg["data"]["target_col"]]

    preproc = build_preprocessor(X_train)
    X_train_t = preproc.fit_transform(X_train)
    X_val_t = preproc.transform(X_val)
    X_test_t = preproc.transform(X_test)
    feature_names = preproc.get_feature_names_out()
    joblib.dump(preproc, "models/preprocessor.joblib")

    run_feature_selection_and_pca(X_train_t, y_train, feature_names)

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    rs = cfg["modeling"]["random_state"]

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=500, class_weight="balanced", C=0.5, random_state=rs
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
    best_name, best_val_prauc, best_val_thresh = None, -1.0, 0.5
    plt.figure(figsize=(8, 6))

    for name, model in models.items():
        if name == "RandomForest":
            sub_n = min(cfg["modeling"]["use_train_subsample_for_rf"], len(y_train))
            rng = np.random.RandomState(rs)
            idx = rng.choice(len(y_train), size=sub_n, replace=False)
            model.fit(X_train_t[idx], y_train.iloc[idx])
        else:
            model.fit(X_train_t, y_train)

        val_prob = model.predict_proba(X_val_t)[:, 1]
        test_prob = model.predict_proba(X_test_t)[:, 1]

        val_prauc = average_precision_score(y_val, val_prob)
        _, val_thresh = recall_at_fpr(y_val, val_prob, cfg["business"]["target_fpr"])
        test_prauc = average_precision_score(y_test, test_prob)
        test_roc = roc_auc_score(y_test, test_prob)
        rec_5fpr, thresh_5fpr = recall_at_fpr(
            y_test, test_prob, cfg["business"]["target_fpr"]
        )
        f2 = fbeta_score(y_test, (test_prob >= thresh_5fpr).astype(int), beta=2)
        net_savings = compute_business_kpi(
            test_df,
            y_test.values,
            test_prob,
            thresh_5fpr,
            cfg["business"]["manual_review_cost"],
        )

        prec, rec, _ = precision_recall_curve(y_test, test_prob)
        plt.plot(rec, prec, label=f"{name} (PR-AUC={test_prauc:.4f})")

        results.append({
            "model": name,
            "val_pr_auc": round(val_prauc, 4),
            "test_pr_auc": round(test_prauc, 4),
            "test_roc_auc": round(test_roc, 4),
            "recall_at_5pct_fpr": round(rec_5fpr, 4),
            "f2_at_5pct_fpr": round(f2, 4),
            "threshold_5pct_fpr": round(thresh_5fpr, 4),
            "net_fraud_savings_usd": round(net_savings, 2),
        })
        joblib.dump(model, f"models/{name}.joblib")

        if val_prauc > best_val_prauc:
            best_val_prauc = val_prauc
            best_name = name
            best_val_thresh = val_thresh

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Out-of-Time Precision-Recall Curves (Test Months 6–7)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/pr_curve.png", dpi=150)
    plt.close()

    res_df = pd.DataFrame(results).sort_values("test_pr_auc", ascending=False)
    res_df.to_csv("models/model_comparison.csv", index=False)
    with open("models/best_model_meta.json", "w") as f:
        json.dump(
            {
                "best_model": best_name,
                "val_pr_auc": round(best_val_prauc, 4),
                "calibrated_threshold_5pct_fpr": round(best_val_thresh, 6),
            },
            f,
            indent=2,
        )
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
