import json
import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from src.preprocess import clean_and_engineer_features

app = FastAPI(title="Bank Account Fraud Detection API", version="1.0.0")
preproc = joblib.load("models/preprocessor.joblib")

best_name = "LightGBM"
threshold = 0.5
meta_path = Path("models/best_model_meta.json")
if meta_path.exists():
    with open(meta_path) as f:
        meta = json.load(f)
        best_name = meta.get("best_model", "LightGBM")
        threshold = float(meta.get("calibrated_threshold_5pct_fpr", 0.5))

model = joblib.load(f"models/{best_name}.joblib")


class ApplicationPayload(BaseModel):
    records: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "model": best_name, "threshold": threshold}


@app.post("/predict")
def predict(payload: ApplicationPayload):
    df = pd.DataFrame(payload.records)
    df_feat = clean_and_engineer_features(df)
    X_t = preproc.transform(df_feat.drop(columns=["fraud_bool", "month"], errors="ignore"))
    probs = model.predict_proba(X_t)[:, 1]
    return {
        "fraud_probabilities": [round(float(p), 5) for p in probs],
        "decision": ["REVIEW" if p >= threshold else "APPROVE" for p in probs],
    }
