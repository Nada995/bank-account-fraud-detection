import json
import yaml
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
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

from src.preprocess import clean_and_engineer_features, temporal_split


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg["data"]["raw_path"])
    df = clean_and_engineer_features(df)
    _, val_df, test_df = temporal_split(df, cfg)

    drop_cols = [cfg["data"]["target_col"], cfg["data"]["time_col"]]
    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df[cfg["data"]["target_col"]]
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[cfg["data"]["target_col"]]

    preproc = joblib.load("models/preprocessor.joblib")
    best_name = "LightGBM"
    if Path("models/best_model_meta.json").exists():
        with open("models/best_model_meta.json") as f:
            best_name = json.load(f).get("best_model", "LightGBM")
    model = joblib.load(f"models/{best_name}.joblib")

    X_val_t = preproc.transform(X_val)
    X_test_t = preproc.transform(X_test)
    feature_names = preproc.get_feature_names_out()

    sample_n = min(cfg["modeling"]["shap_sample_size"], len(X_test_t))
    X_shap = pd.DataFrame(X_test_t[:sample_n], columns=feature_names)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_shap)

    plt.figure()
    shap.summary_plot(shap_values, X_shap, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_summary.png", dpi=150)
    plt.close()

    test_prob = model.predict_proba(X_test_t)[:, 1]
    thresh = np.quantile(test_prob[y_test == 0], 1.0 - cfg["business"]["target_fpr"])
    y_pred = (test_prob >= thresh).astype(int)

    sensitive_age = np.where(test_df["customer_age"] >= 50, "Age >= 50", "Age < 50")
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "TPR (Recall)": true_positive_rate,
            "FPR (False Alarm)": false_positive_rate,
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_age,
    )
    print("\n=== Fairness Audit Before Mitigation (customer_age) ===")
    print(mf.by_group)
    dp_diff = demographic_parity_difference(y_test, y_pred, sensitive_features=sensitive_age)
    di_ratio = demographic_parity_ratio(y_test, y_pred, sensitive_features=sensitive_age)
    eo_diff = equalized_odds_difference(y_test, y_pred, sensitive_features=sensitive_age)
    print("Demographic Parity Diff:", round(dp_diff, 4))
    print("Disparate Impact Ratio :", round(di_ratio, 4))
    print("Equalized Odds Diff    :", round(eo_diff, 4))

    val_age = np.where(val_df["customer_age"] >= 50, "Age >= 50", "Age < 50")
    mitigator = ThresholdOptimizer(
        estimator=model,
        constraints="equalized_odds",
        predict_method="predict_proba",
        prefit=True,
    )
    mitigator.fit(X_val_t, y_val, sensitive_features=val_age)
    y_pred_mitigated = mitigator.predict(X_test_t, sensitive_features=sensitive_age)

    mf_mit = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "TPR (Recall)": true_positive_rate,
            "FPR (False Alarm)": false_positive_rate,
        },
        y_true=y_test,
        y_pred=y_pred_mitigated,
        sensitive_features=sensitive_age,
    )
    eo_after = equalized_odds_difference(
        y_test, y_pred_mitigated, sensitive_features=sensitive_age
    )
    print("\n=== Fairness Audit After ThresholdOptimizer (Equalized Odds) ===")
    print(mf_mit.by_group)
    print("Equalized Odds Diff After:", round(eo_after, 4))

    mf_emp = MetricFrame(
        metrics={
            "FPR": false_positive_rate,
            "TPR": true_positive_rate,
            "selection_rate": selection_rate,
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=test_df["employment_status"],
    )
    mf_emp.by_group.to_csv("reports/fairness_by_employment_status.csv")


if __name__ == "__main__":
    main()
