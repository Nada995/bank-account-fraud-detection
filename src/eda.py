import yaml
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path("reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg["data"]["raw_path"])
    print(f"Shape: {df.shape}")
    print(f"Duplicates: {df.duplicated().sum()}")
    print(f"Fraud rate: {df['fraud_bool'].mean():.4%}")

    sentinel_cols = [
        "prev_address_months_count",
        "current_address_months_count",
        "bank_months_count",
        "session_length_in_minutes",
        "device_distinct_emails_8w",
        "intended_balcon_amount",
    ]
    neg_summary = {c: round((df[c] < 0).mean() * 100, 2) for c in sentinel_cols}
    pd.Series(neg_summary, name="pct_negative_missing").to_csv(
        "reports/missing_sentinel_summary.csv"
    )

    # IQR flags are descriptive; unusual valid values may be fraud signals.
    outliers = []
    for col in df.select_dtypes(include="number").columns:
        if col in ("fraud_bool", "month"):
            continue
        values = df[col].dropna()
        if col in sentinel_cols:
            values = values[values >= 0]
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        outliers.append({
            "feature": col, "valid_count": len(values),
            "q1": q1, "q3": q3, "lower_bound": lower,
            "upper_bound": upper, "outlier_count": count,
            "outlier_pct": 100 * count / len(values),
            "zero_iqr": bool(iqr == 0),
        })
    pd.DataFrame(outliers).to_csv("reports/outlier_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df["fraud_bool"].value_counts().plot(
        kind="bar", ax=axes[0], color=["#2b5c8f", "#d9534f"]
    )
    axes[0].set_title("Class Imbalance (0 = Legit, 1 = Fraud)")
    axes[0].set_ylabel("Applications")

    monthly = df.groupby("month")["fraud_bool"].mean() * 100
    monthly.plot(kind="line", marker="o", ax=axes[1], color="#d9534f")
    axes[1].set_title("Monthly Fraud Prevalence Drift (%)")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Fraud Rate (%)")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_imbalance_and_drift.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["employment_status", "housing_status", "device_os"]):
        rate = (df.groupby(col)["fraud_bool"].mean() * 100).sort_values(ascending=False)
        rate.plot(kind="bar", ax=ax, color="#3b7a57")
        ax.set_title(f"Fraud Rate (%) by {col}")
        ax.set_ylabel("Fraud Rate (%)")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_categorical_fraud_rates.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    (df.groupby("customer_age")["fraud_bool"].mean() * 100).plot(
        kind="bar", color="#4a6fa5"
    )
    plt.title("Fraud Rate (%) by Customer Age Decade")
    plt.ylabel("Fraud Rate (%)")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_age_fraud_rate.png", dpi=150)
    plt.close()

    num_df = df.select_dtypes(include=[np.number]).sample(
        n=min(100_000, len(df)), random_state=42
    )
    corr = num_df.corr()
    top_cols = corr["fraud_bool"].abs().sort_values(ascending=False).head(15).index
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr.loc[top_cols, top_cols], annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix (Top 14 Features Correlated with Fraud)")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close()
    print("EDA figures saved to reports/figures/")


if __name__ == "__main__":
    main()
