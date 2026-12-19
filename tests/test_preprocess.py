import numpy as np
import pandas as pd
from src.preprocess import clean_and_engineer_features, temporal_split


def _sample_df():
    return pd.DataFrame({
        "fraud_bool": [0, 1, 0],
        "income": [0.5, 0.2, 0.8],
        "prev_address_months_count": [-1, 12, 24],
        "current_address_months_count": [10, -1, 36],
        "bank_months_count": [-1, 6, 12],
        "session_length_in_minutes": [-1.0, 5.5, 12.0],
        "device_distinct_emails_8w": [1, -1, 2],
        "intended_balcon_amount": [-5.0, 20.0, 50.0],
        "velocity_6h": [100.0, 500.0, 50.0],
        "velocity_24h": [200.0, 500.0, 100.0],
        "velocity_4w": [400.0, 1000.0, 200.0],
        "proposed_credit_limit": [500.0, 1500.0, 1000.0],
        "phone_home_valid": [1, 0, 1],
        "phone_mobile_valid": [1, 0, 0],
        "month": [2, 5, 7],
    })


def test_sentinel_missing_flags_and_nan():
    cleaned = clean_and_engineer_features(_sample_df())
    assert cleaned["prev_address_months_count_is_missing"].tolist() == [1, 0, 0]
    assert np.isnan(cleaned.loc[0, "prev_address_months_count"])
    assert np.isnan(cleaned.loc[0, "intended_balcon_amount"])
    assert cleaned["valid_phone_count"].tolist() == [2, 0, 1]


def test_temporal_split_no_leakage():
    cfg = {
        "data": {
            "time_col": "month",
            "train_months": [0, 1, 2, 3, 4],
            "val_months": [5],
            "test_months": [6, 7],
        }
    }
    train, val, test = temporal_split(_sample_df(), cfg)
    assert train["month"].max() < val["month"].min()
    assert val["month"].max() < test["month"].min()
