import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SENTINEL_MISSING_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]

CAT_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()

    for col in SENTINEL_MISSING_COLS:
        df[f"{col}_is_missing"] = (df[col] < 0).astype(int)
        df.loc[df[col] < 0, col] = np.nan

    df["intended_balcon_is_missing"] = (df["intended_balcon_amount"] < 0).astype(int)
    df.loc[df["intended_balcon_amount"] < 0, "intended_balcon_amount"] = np.nan

    df["velocity_spike_6h_24h"] = df["velocity_6h"] / (df["velocity_24h"] + 1e-5)
    df["velocity_spike_24h_4w"] = df["velocity_24h"] / (df["velocity_4w"] + 1e-5)
    df["credit_to_income_ratio"] = df["proposed_credit_limit"] / (df["income"] + 0.05)
    df["valid_phone_count"] = df["phone_home_valid"] + df["phone_mobile_valid"]
    df["address_tenure_ratio"] = (
        df["current_address_months_count"].fillna(0)
        / (df["prev_address_months_count"].fillna(0) + 1.0)
    )
    return df


def temporal_split(df: pd.DataFrame, cfg: dict):
    tcol = cfg["data"]["time_col"]
    train = df[df[tcol].isin(cfg["data"]["train_months"])].copy()
    val = df[df[tcol].isin(cfg["data"]["val_months"])].copy()
    test = df[df[tcol].isin(cfg["data"]["test_months"])].copy()
    return train, val, test


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    cat_features = [c for c in CAT_COLS if c in X_train.columns]
    num_features = [c for c in X_train.columns if c not in cat_features]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_features),
        ("cat", cat_pipe, cat_features),
    ])


def run_feature_selection_and_pca(
    X_train_t, y_train, feature_names, out_dir="reports/figures"
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)
    idx = rng.choice(len(y_train), size=min(100_000, len(y_train)), replace=False)
    mi = mutual_info_classif(X_train_t[idx], y_train.iloc[idx], random_state=42)
    mi_df = pd.DataFrame({"feature": feature_names, "mi_score": mi}).sort_values(
        "mi_score", ascending=False
    )
    mi_df.head(20).to_csv("reports/top20_mutual_info.csv", index=False)

    pca = PCA(n_components=min(20, X_train_t.shape[1]), random_state=42)
    pca.fit(X_train_t[idx])
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o")
    plt.axhline(0.90, color="r", linestyle="--", label="90% Variance")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance (Training Set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/pca_variance.png", dpi=150)
    plt.close()
    return mi_df
