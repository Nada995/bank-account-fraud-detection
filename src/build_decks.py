from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt


def add_title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullet_slide(prs, title, bullets, img_path=None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1]
    if img_path and Path(img_path).exists():
        body.width = Inches(6.2)
    tf = body.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.font.size = Pt(16)
        p.space_after = Pt(8)
    if img_path and Path(img_path).exists():
        slide.shapes.add_picture(
            str(img_path), Inches(7.0), Inches(1.6), width=Inches(5.8)
        )


def make_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def build_technical_deck():
    prs = make_prs()
    add_title_slide(
        prs,
        "Bank Account Fraud Detection: Technical Deep Dive",
        "Temporal Validation, Gradient Boosting, SHAP & Fairlearn | BAF NeurIPS 2022",
    )
    add_bullet_slide(prs, "1. Problem Framing & Evaluation", [
        "Binary classification (fraud_bool) on 1M applications (1.10% fraud rate).",
        "Temporal split: Months 0–4 Train, Month 5 Val, Months 6–7 Out-of-Time Test.",
        "Primary metrics: PR-AUC, Recall @ 5% FPR, ROC-AUC, and F2-Score.",
        "Business KPI: Net Fraud Savings = Fraud Prevented ($) - Review Cost ($25/FP).",
    ])
    add_bullet_slide(prs, "2. Data Understanding & Sentinel Missingness", [
        "32 features (18 int64, 9 float64, 5 categorical); zero explicit NaNs.",
        "Missingness encoded as negative sentinels (-1 in address/bank/session/device).",
        "Preserved missingness via binary *_is_missing flags before median imputation.",
        "credit_risk_score legitimately spans [-176, 387] and is not sentinel-masked.",
    ], "reports/figures/eda_imbalance_and_drift.png")
    add_bullet_slide(prs, "3. Exploratory Data Analysis", [
        "Severe class imbalance (~1.10% positive) with temporal drift across months 0–7.",
        "Strong fraud rate shifts across device_os, housing_status, and customer_age.",
        "Linear correlations mapped on sampled training records.",
    ], "reports/figures/eda_correlation_heatmap.png")
    add_bullet_slide(prs, "4. Feature Engineering, Selection & PCA", [
        "Engineered velocity_spike_6h_24h, velocity_spike_24h_4w, credit_to_income_ratio.",
        "Added address_tenure_ratio and valid_phone_count.",
        "Feature Selection: Mutual Information ranking saved to top20_mutual_info.csv.",
        "PCA analyzed for variance compression; full engineered features kept for trees.",
    ], "reports/figures/pca_variance.png")
    add_bullet_slide(prs, "5. Model Benchmarking Results", [
        "Benchmarked Logistic Regression, Random Forest, XGBoost (hist), LightGBM.",
        "Handled 1.10% class imbalance via balanced weights / scale_pos_weight.",
        "Best Val PR-AUC: [INSERT BEST MODEL] | Test PR-AUC: [INSERT VALUE].",
        "Recall @ 5% FPR: [INSERT VALUE] | Net Fraud Savings: $[INSERT VALUE].",
    ], "reports/figures/pr_curve.png")
    add_bullet_slide(prs, "6. Model Explainability (SHAP)", [
        "Computed TreeExplainer SHAP values on 2,000 out-of-time test applications.",
        "Top global drivers: [INSERT TOP 3 SHAP FEATURES FROM PLOT].",
        "Supports per-application waterfall explanations for analyst review.",
    ], "reports/figures/shap_summary.png")
    add_bullet_slide(prs, "7. Bias & Fairness Audit (Fairlearn)", [
        "Audited protected groups: customer_age (>=50 vs <50) and employment_status.",
        "Pre-mitigation Disparate Impact Ratio: [INSERT] | Eq. Odds Diff: [INSERT].",
        "Observed FPR disparity on older applicants requires threshold calibration.",
    ], "reports/figures/eda_age_fraud_rate.png")
    add_bullet_slide(prs, "8. Fairness Mitigation (ThresholdOptimizer)", [
        "Applied Fairlearn ThresholdOptimizer (equalized_odds) on Val Month 5.",
        "Post-mitigation Equalized Odds Diff reduced to: [INSERT VALUE].",
        "Quantified fairness-recall trade-off across age cohorts on Months 6–7.",
    ])
    add_bullet_slide(prs, "9. MLOps, Deployment & GenAI Extension", [
        "Modular src/ pipeline + YAML config + saved models/ artifacts.",
        "Dockerized FastAPI service (/health, /predict) + pytest CI workflow.",
        "GenAI helper converts SHAP feature drivers into plain-English analyst memos.",
    ])
    prs.save("reports/Technical_Deck.pptx")


def build_business_deck():
    prs = make_prs()
    add_title_slide(
        prs,
        "Stopping Account-Opening Fraud Fairly & Profitably",
        "Executive Business Case, ROI & Governance Plan",
    )
    add_bullet_slide(prs, "1. Executive Summary", [
        "Account-opening fraud creates credit losses and operational review bottlenecks.",
        "Our ML risk engine scores high-risk applications at onboarding in milliseconds.",
        "Designed with strict friction caps (<=5% false alarms) and fairness guardrails.",
    ])
    add_bullet_slide(prs, "2. The Business Challenge", [
        "Only 1.1% of 1M historical applications are fraud—hard for static rules.",
        "False Negatives = direct credit limit exposure losses.",
        "False Positives = declined legitimate customers + $25/case review cost.",
    ], "reports/figures/eda_imbalance_and_drift.png")
    add_bullet_slide(prs, "3. Proposed AI Solution", [
        "Real-time scoring evaluates velocity, credit history, and device signals.",
        "Low-risk applicants approve instantly; high-risk cases route to analysts.",
        "Threshold calibrated so >=95% of legitimate customers face zero friction.",
    ])
    add_bullet_slide(prs, "4. Business Performance & Financial ROI", [
        "Model captures [INSERT RECALL @ 5% FPR]% of fraud in Test Months 6–7.",
        "Projected Net Fraud Savings: $[INSERT NET SAVINGS] after review costs.",
        "Outperforms linear baseline by $[INSERT UPLIFT] in net savings.",
    ])
    add_bullet_slide(prs, "5. Subgroup Risk Insights", [
        "Risk varies substantially across channels, housing, and device profiles.",
        "Automated scoring adapts faster than manual rules as fraudsters shift tactics.",
    ], "reports/figures/eda_categorical_fraud_rates.png")
    add_bullet_slide(prs, "6. Transparency for Regulators & Customers", [
        "No black-box decisions: every flagged case includes clear reason codes.",
        "GenAI Investigator Brief turns risk drivers into 3-bullet plain-English memos.",
        "Supports Adverse Action compliance and faster human-analyst triage.",
    ])
    add_bullet_slide(prs, "7. Ethical AI & Fair Lending Governance", [
        "Audited model decisions across age groups and employment statuses.",
        "Detected higher false-alarm rates on applicants aged 50+ under one cutoff.",
        "Deployed fairness-aware thresholds to equalize error rates across age cohorts.",
    ])
    add_bullet_slide(prs, "8. Key Risks & Mitigations", [
        "Concept Drift: Fraud evolves -> Mitigate with monthly retraining & alerts.",
        "Synthetic Training Data: Recalibrate on live pilot data before full launch.",
        "Fallback Plan: Instant rollback via versioned Docker containers.",
    ])
    add_bullet_slide(prs, "9. 90-Day Rollout Roadmap", [
        "Days 1–30: Shadow deployment alongside existing rules (zero customer impact).",
        "Days 31–60: 20% A/B pilot with fraud ops team + analyst feedback loop.",
        "Days 61–90: Full rollout with automated fairness & PR-AUC monitoring.",
    ])
    prs.save("reports/Business_Deck.pptx")


if __name__ == "__main__":
    Path("reports").mkdir(exist_ok=True)
    build_technical_deck()
    build_business_deck()
    print("Saved reports/Technical_Deck.pptx and reports/Business_Deck.pptx")
