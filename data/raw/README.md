# Raw Data Directory

Download `Base.csv` from the **NeurIPS 2022 Bank Account Fraud Dataset Suite** on Kaggle:
- Dataset slug: `sgpjesus/bank-account-fraud-dataset-neurips-2022`
- Place the file at: `data/raw/Base.csv`


## Key Results (Out-of-Time Test: Months 6–7)
| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 5% FPR | Net Savings ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.1878** | **0.1784** | **0.8847** | **52.36%** | **$1,179,225** |
| Logistic Regression | 0.1563 | 0.1601 | 0.8818 | 49.90% | $1,152,735 |
| LightGBM | 0.1595 | 0.1505 | 0.8748 | 49.31% | $1,114,220 |
| Random Forest | 0.1266 | 0.1310 | 0.8623 | 45.52% | $1,049,130 |

- **Fairness Audit (`customer_age`):** Pre-mitigation Disparate Impact = `0.3158`, Equalized Odds Diff = `0.2261` (`Age >= 50` FPR = `11.59%` vs. `Age < 50` FPR = `3.72%`).
