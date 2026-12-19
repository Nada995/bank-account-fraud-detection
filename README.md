# Bank Account Opening Fraud Detection (End-to-End ML Capstone)

An end-to-end, fairness-audited machine learning pipeline predicting fraudulent bank account applications using the **NeurIPS 2022 Bank Account Fraud (BAF) Dataset Suite (`Base.csv`)**.

## Project Highlights
- **Leakage-Free Temporal Validation:** Out-of-time split (`month` 0–4 train, 5 validation, 6–7 test).
- **Domain Feature Engineering:** Sentinel `-1` missingness flags, velocity spike ratios, credit-to-income ratio, address stability, Mutual Information selection, and PCA variance analysis.
- **Model Benchmarking:** Logistic Regression, Random Forest, XGBoost, and LightGBM evaluated on **PR-AUC**, **Recall @ 5% FPR**, **ROC-AUC**, **F2-Score**, and **Net Fraud Savings ($)**.
- **Ethical AI & Fairness Audit:** SHAP global/local explainability + `Fairlearn` bias audit across `customer_age` and `employment_status`, mitigated via `ThresholdOptimizer` (Equalized Odds).
- **Deployment & GenAI (Bonus):** Dockerized FastAPI service, GitHub Actions CI, and LLM-ready analyst memos.

## Quickstart
```bash
pip install -r requirements.txt
# Download Base.csv from Kaggle (sgpjesus/bank-account-fraud-dataset-neurips-2022) to data/raw/Base.csv

python -m src.eda
python -m src.train_evaluate
python -m src.explain_audit
python -m src.build_decks

pytest -v
uvicorn app.main:app --reload
