# Capstone Project Report: Fair & Explainable Bank Account Fraud Detection

**Domain:** Finance — Detect Fraudulent Transactions  
**Dataset:** Bank Account Fraud (BAF) Suite — `Base.csv` (NeurIPS 2022)  
**Author:** [Your Name] | **GitHub:** https://github.com/Nada995/bank-account-fraud-detection

---

## 1. Problem Understanding & Framing
- **Business Context:** Retail banks face direct credit losses from fraudulent account openings while risking customer attrition and regulatory penalties when legitimate applicants are falsely flagged.
- **Task Type:** Supervised **Binary Classification** (`fraud_bool` ∈ {0, 1}) under 1.10% class imbalance and temporal shift across months 0–7.
- **Evaluation Strategy:**
  - *Technical Metrics:* **PR-AUC** (primary), **Recall @ 5% FPR**, **ROC-AUC**, and **F2-Score**.
  - *Business KPI:* **Net Fraud Savings** = `Sum(TP * proposed_credit_limit) - (FP * $25 review cost)`.
  - *Fairness KPI:* Disparate Impact Ratio ≥ 0.80 and Equalized Odds parity across `customer_age` and `employment_status`.

## 2. Data Collection & Understanding
- **Source:** Kaggle `sgpjesus/bank-account-fraud-dataset-neurips-2022` (`Base.csv`), 1,000,000 rows × 32 columns.
- **Missing Value Encoding:** No explicit `NaN` cells; negative sentinels (`-1` or `< 0`) indicate missingness in duration/count fields and `intended_balcon_amount`. `credit_risk_score` naturally spans `[-176, 387]`.

## 3. Data Preprocessing, Applied EDA & Feature Engineering
- **Temporal Split:** Months 0–4 Train, Month 5 Validation, Months 6–7 Out-of-Time Test. Imputers and scalers are fit **only** on Train.
- **Engineered Features:** `*_is_missing` flags, `velocity_spike_6h_24h`, `velocity_spike_24h_4w`, `credit_to_income_ratio`, `valid_phone_count`, and `address_tenure_ratio`.
- **Feature Selection & PCA:** Ranked top 20 features via Mutual Information (`reports/top20_mutual_info.csv`) and evaluated PCA variance (`reports/figures/pca_variance.png`).

## 4. Model Implementation & Comparison
*(Populate from `models/model_comparison.csv` after running `python -m src.train_evaluate`.)*

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 5% FPR | F2 @ 5% FPR | Net Fraud Savings ($) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |
| Random Forest | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |
| XGBoost | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |
| LightGBM | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |

## 5. Ethical AI, Explainability & Bias Auditing
- **SHAP Explainability:** `reports/figures/shap_summary.png`.
- **Limitations:** 1.10% base rate probability scaling, monthly concept drift, synthetic CTGAN dataset provenance, and correlated proxy features.
- **Fairness Audit (`python -m src.explain_audit`):**
  - *Before Mitigation (`customer_age` ≥ 50 vs. < 50):* Disparate Impact = `[INSERT]`, Equalized Odds Diff = `[INSERT]`.
  - *After `ThresholdOptimizer` (Equalized Odds):* Equalized Odds Diff = `[INSERT]`.
  - *Employment Status Subgroup Audit:* Saved in `reports/fairness_by_employment_status.csv`.

## 6. Deployment, MLOps & Generative AI (Bonus)
- Dockerized FastAPI service (`app/main.py`, `app/Dockerfile`), GitHub Actions CI (`.github/workflows/ci.yml`), and SHAP-to-English GenAI memo generator (`src/genai_explainer.py`).
