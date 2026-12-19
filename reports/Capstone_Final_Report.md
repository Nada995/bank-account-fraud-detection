# Capstone Project Report: Fair & Explainable Bank Account Fraud Detection

**Domain:** Finance — Account Opening Fraud Detection  
**Dataset:** Bank Account Fraud (BAF) Suite — `Base.csv` (NeurIPS 2022)  
**Author:** Nada AlSalman | **GitHub:** https://github.com/Nada995/bank-account-fraud-detection

---

**Programme:** Asian Institute of Management | Pillar 5 — Module 12

**Evidence status:** The following numerical results are from the existing published experiment. The revised code calibrates the operational threshold on validation data; updated test metrics and mitigation outcomes require re-execution with Base.csv. No new experiment results are claimed.

## 1. Problem Understanding & Framing
- **Business Context:** Retail banks face direct credit losses from fraudulent account openings while risking customer attrition and regulatory penalties when legitimate applicants are falsely flagged.
- **Task Type:** Supervised **Binary Classification** (`fraud_bool` ∈ {0, 1}) on 1,000,000 applications (0 duplicates, 1.1029% overall fraud rate) with temporal shift across months 0–7.
- **Evaluation Strategy:**
  - *Technical Metrics:* **PR-AUC** (primary), **Recall @ 5% FPR**, **ROC-AUC**, and **F2-Score**.
  - *Business KPI:* **Net Fraud Savings** = `Sum(TP * proposed_credit_limit) - (FP * $25 review cost)`.
  - *Fairness KPI:* Disparate Impact Ratio ≥ 0.80 and Equalized Odds parity across `customer_age` and `employment_status`.

## 2. Data Collection & Understanding
- **Source:** Kaggle `sgpjesus/bank-account-fraud-dataset-neurips-2022` (`Base.csv`), 1,000,000 rows × 32 columns. The dataset consists of synthetic applications derived from anonymized banking data. The complete schema, published ranges and missing-value conventions are in reports/data_dictionary.csv; the data dictionary script fills observed statistics from the downloaded Base.csv.
- **Missing Value Encoding:** No explicit `NaN` cells; negative sentinels (`-1` or `< 0`) indicate missingness in duration/count fields and `intended_balcon_amount`. `credit_risk_score` naturally spans `[-176, 387]`.

## 3. Data Preprocessing, Applied EDA & Feature Engineering
- **Temporal Split:** Months 0–4 Train (`675,666` rows, `6,740` fraud / `0.9975%`), Month 5 Validation, Months 6–7 Out-of-Time Test. Imputers and scalers are fit **only** on Train (`61` transformed features).
- **Engineered Features:** `*_is_missing` flags, `velocity_spike_6h_24h`, `velocity_spike_24h_4w`, `credit_to_income_ratio`, `valid_phone_count`, and `address_tenure_ratio`.
- **Feature Selection & PCA:** Top features ranked via Mutual Information (`reports/top20_mutual_info.csv`) and PCA variance plotted (`reports/figures/pca_variance.png`).

- **Outliers:** The revised EDA computes IQR flags after excluding documented negative missing sentinels. Valid extreme values are retained because they can be fraud signals. The ranking and PCA are exploratory, not a claim that a reduced-feature model was trained.

## 4. Model Implementation & Comparison (Historical Benchmark)

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 5% FPR | F2 @ 5% FPR | Threshold | Net Fraud Savings ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.1878** | **0.1784** | **0.8847** | **0.5236** | **0.3260** | 0.6719 | **$1,179,225.00** |
| Logistic Regression | 0.1563 | 0.1601 | 0.8818 | 0.4990 | 0.3116 | 0.7150 | $1,152,735.00 |
| LightGBM | 0.1595 | 0.1505 | 0.8748 | 0.4931 | 0.3081 | 0.6124 | $1,114,220.00 |
| Random Forest | 0.1266 | 0.1310 | 0.8623 | 0.4552 | 0.2857 | 0.5559 | $1,049,130.00 |

- **Model Choice:** XGBoost has the highest validation average precision. The retrospective test ROC operating point attained 52.36% recall at the 5% FPR target, and simulated net savings of $1,179,225 (+$26,490 relative to Logistic Regression). These use a test-derived cutoff and are not deployment estimates. The published validation cutoff was 0.681459; the revised code evaluates that kind of fixed cutoff on the test set without tuning on test labels. Average precision is the PR summary used here, rather than trapezoidal integration.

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
    - The revised code compares balanced-accuracy and accuracy objectives on validation and test. Improved recall is a hypothesis, not an observed result; no mitigation is adopted for production without checking utility and errors.
  - *Employment Status Subgroup Audit:* Saved in `reports/fairness_by_employment_status.csv`.

## 6. Deployment, MLOps & Generative AI (Bonus)
- FastAPI and Docker definitions, CI workflow, and a prompt-building helper are implemented. Deployment and CI success must be verified after the revised pipeline is run; no live service or LLM integration is claimed.

## 7. Communication & Reproducibility
The public repository provides scripts, a notebook, reusable model artifacts, EDA figures, two 10-slide presentations and configuration. The notebook invokes the same pipeline; it does not contain invented execution outputs. The EDA report includes outlier handling, mutual information and PCA. The source decks contain historical metrics and must be reconciled with updated fixed-threshold results before final submission.

## 8. Business Impact, Risk & Governance
The simulated KPI values flagged fraud exposure at the proposed credit limit and subtracts $25 per false-positive review. Currency and loss realization are modeling assumptions, not observed recoveries. The model is a decision-support tool; review flagged applications rather than automatically reject them. Evaluate whether group-wise postprocessing is appropriate with privacy, risk and compliance stakeholders. Monitor monthly AP, FPR, recall, subgroup sample sizes and error gaps, and operational cost. Roll back the versioned model, preprocessor and threshold if limits are breached. The synthetic data, proxy attributes, class imbalance and temporal drift limit generalizability. SHAP is not causal evidence. Weighted model scores are not calibrated probabilities.

## 9. Generative AI Acknowledgment
ChatGPT assisted with code review, documentation, presentation design and the illustrative analyst memo. The memo example is explicitly hypothetical, and its human reviewer must verify the evidence. Reported historical metrics come from repository outputs, not generated text. No live LLM integration or demo video is claimed.

## References
- Jesus et al. (2022), Bank Account Fraud Dataset Suite, NeurIPS Datasets and Benchmarks. https://github.com/feedzai/bank-account-fraud
- BAF dataset datasheet: https://raw.githubusercontent.com/feedzai/bank-account-fraud/main/documents/datasheet.pdf
- scikit-learn: https://scikit-learn.org/
- SHAP: https://shap.readthedocs.io/
- Fairlearn: https://fairlearn.org/
- Project repository: https://github.com/Nada995/bank-account-fraud-detection
