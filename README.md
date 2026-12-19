# Fair & Explainable Bank Account Fraud Detection
**Nada AlSalman | AIM AI & Machine Learning Programme — Module 12**

End-to-end binary classification of synthetic bank account opening applications from the NeurIPS 2022 BAF Suite. The system supports fraud investigator review, not automatic denial.

## Evaluation design
- Months 0–4: training; month 5: validation and operating-point calibration; months 6–7: untouched time-based test.
- Logistic Regression, Random Forest, XGBoost and LightGBM.
- Train-only preprocessing, mutual-information ranking and PCA analysis; class weights address imbalance.
- Average precision (reported as PR-AUC), ROC-AUC, recall, precision, F2, FPR and a simulated business KPI.
- SHAP and Fairlearn: age and employment audit; compare mitigation strategies without automatically deploying them.

## Published experiment and revision
The original run selected XGBoost (validation AP 0.1878; test AP 0.1784; test ROC-AUC 0.8847). Its test-derived operating point is a retrospective benchmark only. The revised evaluation uses the validation-derived threshold for test performance and simulated savings. Re-execute the revised pipeline to produce updated deployment metrics; do not mix old and new results.

## Quick start
Use Python 3.11 from the repository root. Download BAF Base.csv from [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) and place it at `data/raw/Base.csv`. Raw data is not redistributed here.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data_dictionary
python -m src.eda
python -m src.train_evaluate
python -m src.explain_audit
python -m pytest -v
```

## Deliverables
- [Final report](reports/Capstone_Final_Report.md)
- [PDF report](reports/Nada_AlSalman_Capstone_Final_Report.pdf)
- [Data dictionary](reports/data_dictionary.csv)
- [Technical presentation](reports/Technical_Deck.pptx)
- [Business presentation](reports/Business_Deck.pptx)
- [Notebook](notebooks/Capstone_Analysis.ipynb)
- [Model metrics](models/model_comparison.csv)
- [GenAI example](reports/GenAI_Example.md)

## Local deployment
After generating compatible model artifacts, run:
```bash
python -m uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs and check /health. The API scores applications for human review. Use only synthetic sample data for testing. Build the Docker image from the repository root: `docker build -f app/Dockerfile -t baf-capstone .`. Run with `docker run --rm -p 8000:8000 baf-capstone`.

## Governance
Scores are not calibrated probabilities. Monitor drift, fraud recall, false alarms, subgroup errors and realized costs; investigate degradation before retraining. Retain prior versions of the model, preprocessing pipeline, threshold and configuration for rollback. Fairness metrics are diagnostic and not legal conclusions. No production deployment is claimed.

## Sources
- [BAF project and data documentation](https://github.com/feedzai/bank-account-fraud)
- [BAF datasheet](https://raw.githubusercontent.com/feedzai/bank-account-fraud/main/documents/datasheet.pdf)
- [scikit-learn](https://scikit-learn.org/), [SHAP](https://shap.readthedocs.io/), [Fairlearn](https://fairlearn.org/).
