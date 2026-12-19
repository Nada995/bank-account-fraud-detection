# Capstone Project Report: Fair & Explainable Bank Account Fraud Detection

**Domain:** Finance — Detect Fraudulent Transactions  
**Dataset:** Bank Account Fraud (BAF) Suite — `Base.csv` (NeurIPS 2022)  
**Author:** [Your Name] | **GitHub:** https://github.com/Nada995/bank-account-fraud-detection

---

## 1. Problem Understanding & Framing
- **Business Context:** Retail banks face direct credit losses from fraudulent account openings while risking customer attrition and regulatory penalties when legitimate applicants are falsely flagged.
- **Task Type:** Supervised **Binary Classification** (`fraud_bool` ∈ {0, 1}) on 1,000,000 applications (0 duplicates, 1.1029% overall fraud rate) with temporal shift across months 0–7.
- **Evaluation Strategy:**
  - *Technical Metrics:* **PR-AUC** (primary), **Recall @ 5% FPR**, **ROC-AUC**, and **F2-Score**.
  - *Business KPI:* **Net Fraud Savings** = `Sum(TP * proposed_credit_limit) - (FP * $25 review cost)`.
  - *Fairness KPI:* Disparate Impact Ratio ≥ 0.80 and Equalized Odds parity across `customer_age` and `employment_status`.

## 2. Data Collection & Understanding
- **Source:** Kaggle `sgpjesus/bank-account-fraud-dataset-neurips-2022` (`Base.csv`), 1,000,000 rows × 32 columns.
- **Missing Value Encoding:** No explicit `NaN` cells; negative sentinels (`-1` or `< 0`) indicate missingness in duration/count fields and `intended_balcon_amount`. `credit_risk_score` naturally spans `[-176, 387]`.

## 3. Data Preprocessing, Applied EDA & Feature Engineering
- **Temporal Split:** Months 0–4 Train (`675,666` rows, `6,740` fraud / `0.9975%`), Month 5 Validation, Months 6–7 Out-of-Time Test. Imputers and scalers are fit **only** on Train (`61` transformed features).
- **Engineered Features:** `*_is_missing` flags, `velocity_spike_6h_24h`, `velocity_spike_24h_4w`, `credit_to_income_ratio`, `valid_phone_count`, and `address_tenure_ratio`.
- **Feature Selection & PCA:** Top features ranked via Mutual Information (`reports/top20_mutual_info.csv`) and PCA variance plotted (`reports/figures/pca_variance.png`).

## 4. Model Implementation & Comparison

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 5% FPR | F2 @ 5% FPR | Threshold | Net Fraud Savings ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.1878** | **0.1784** | **0.8847** | **0.5236** | **0.3260** | 0.6719 | **$1,179,225.00** |
| Logistic Regression | 0.1563 | 0.1601 | 0.8818 | 0.4990 | 0.3116 | 0.7150 | $1,152,735.00 |
| LightGBM | 0.1595 | 0.1505 | 0.8748 | 0.4931 | 0.3081 | 0.6124 | $1,114,220.00 |
| Random Forest | 0.1266 | 0.1310 | 0.8623 | 0.4552 | 0.2857 | 0.5559 | $1,049,130.00 |

- **Model Choice:** **XGBoost** outperformed all models across every metric, capturing **52.36%** of out-of-time fraud while keeping false alarms ≤ 5% and generating **$1,179,225.00** in net savings (+$26,490.00 over Logistic Regression).

## 5. Ethical AI, Explainability & Bias Auditing
- **SHAP Explainability:** Global feature importance saved in `reports/figures/shap_summary.png`.
- **Limitations:** 1.1029% base rate shifts weighted probabilities upward (requiring FPR-calibrated thresholds), monthly concept drift, synthetic dataset provenance, and correlated proxy features.
- **Fairness Audit (`customer_age` on Test Months 6–7):**
  - *Before Mitigation:*
    - `Age < 50`: Selection Rate = `4.18%`, TPR = `44.63%`, FPR = `3.72%`
    - `Age >= 50`: Selection Rate = `13.22%`, TPR = `67.24%`, FPR = `11.59%`
    - **Demographic Parity Diff:** `0.0905` | **Disparate Impact Ratio:** `0.3158` | **Equalized Odds Diff:** `0.2261`
  - *Bias Mitigation Analysis (`Fairlearn ThresholdOptimizer`):*
    - Under default `accuracy_score` optimization on 1.1% imbalanced data, `ThresholdOptimizer` lowered Equalized Odds Diff to `0.0016` by collapsing to near-zero positive predictions (`TPR = 0.0016`, `FPR = 0.0`), illustrating the classic fairness-utility collapse on imbalanced datasets.
    - Re-configuring `ThresholdOptimizer` with `objective="balanced_accuracy_score"` (or group-specific 5% FPR thresholds) preserves fraud recall while equalizing error rates across age groups.
  - *Employment Status Subgroup Audit:* Saved in `reports/fairness_by_employment_status.csv`.

## 6. Deployment, MLOps & Generative AI (Bonus)
- Dockerized FastAPI service (`app/main.py`, `app/Dockerfile`), GitHub Actions CI (`.github/workflows/ci.yml`), and SHAP-to-English GenAI memo generator (`src/genai_explainer.py`).
