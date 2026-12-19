from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Fintech Navy & Teal Color Palette
NAVY = RGBColor(15, 30, 54)         # #0F1E36
DARK_SLATE = RGBColor(30, 41, 59)   # #1E293B
MUTED = RGBColor(71, 85, 105)       # #475569
LIGHT_BG = RGBColor(248, 250, 252)  # #F8FAFC
WHITE = RGBColor(255, 255, 255)     # #FFFFFF
BORDER = RGBColor(203, 213, 225)    # #CBD5E1
TEAL = RGBColor(13, 148, 136)       # #0D9488
SKY = RGBColor(14, 165, 233)        # #0EA5E9
TEAL_BG = RGBColor(240, 253, 250)   # #F0FDFA
AMBER = RGBColor(217, 119, 6)       # #D97706
AMBER_BG = RGBColor(255, 251, 235)  # #FFFBEB
RED_ACCENT = RGBColor(220, 38, 38)  # #DC2626
ROW_ALT = RGBColor(241, 245, 249)   # #F1F5F9


def make_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def set_slide_bg(slide, rgb):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb


def add_rect(slide, left, top, width, height, fill_rgb, border_rgb=None, rounded=True):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(kind, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    if rounded:
        shp.adjustments[0] = 0.05
    return shp


def add_textbox(
    slide, left, top, width, height, text="", size=14,
    bold=False, color=DARK_SLATE, align=PP_ALIGN.LEFT
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = "Calibri"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    return tb


def add_header_footer(slide, kicker, title, slide_num, total_slides=10):
    set_slide_bg(slide, LIGHT_BG)
    add_rect(slide, 0, 0, 13.333, 0.10, TEAL, rounded=False)
    add_rect(slide, 0, 0.10, 13.333, 1.05, WHITE, BORDER, rounded=False)
    add_textbox(slide, 0.65, 0.18, 10.0, 0.28, kicker.upper(), size=10, bold=True, color=TEAL)
    add_textbox(slide, 0.65, 0.44, 11.8, 0.55, title, size=24, bold=True, color=NAVY)
    add_rect(slide, 0.65, 7.05, 12.03, 0.02, BORDER, rounded=False)
    add_textbox(
        slide, 0.65, 7.12, 9.0, 0.28,
        "Bank Account Opening Fraud Detection  |  BAF NeurIPS 2022",
        size=10, color=MUTED,
    )
    add_textbox(
        slide, 11.5, 7.12, 1.18, 0.28,
        f"{slide_num} / {total_slides}", size=10, bold=True, color=MUTED, align=PP_ALIGN.RIGHT
    )


def add_title_slide(prs, tag, title, subtitle, footer_text):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, NAVY)
    add_rect(slide, 0, 0, 0.25, 7.5, TEAL, rounded=False)
    add_rect(slide, 0.9, 1.65, 3.6, 0.42, TEAL, rounded=True)
    add_textbox(slide, 1.05, 1.71, 3.3, 0.3, tag.upper(), size=11, bold=True, color=WHITE)
    add_textbox(slide, 0.9, 2.3, 11.2, 1.6, title, size=40, bold=True, color=WHITE)
    add_textbox(slide, 0.9, 4.05, 10.5, 0.9, subtitle, size=18, color=RGBColor(203, 213, 225))
    add_rect(slide, 0.9, 5.4, 2.2, 0.06, SKY, rounded=False)
    add_textbox(slide, 0.9, 5.75, 11.0, 0.5, footer_text, size=13, color=RGBColor(148, 163, 184))


def add_bullets_in_card(slide, left, top, width, height, card_title, bullets, accent=NAVY):
    add_rect(slide, left, top, width, height, WHITE, BORDER, rounded=True)
    add_rect(slide, left, top, width, 0.07, accent, rounded=False)
    add_textbox(slide, left + 0.28, top + 0.22, width - 0.56, 0.4, card_title, size=16, bold=True, color=accent)
    tb = slide.shapes.add_textbox(
        Inches(left + 0.28), Inches(top + 0.72), Inches(width - 0.56), Inches(height - 0.9)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"\u25B8  {item}"
        p.font.name = "Calibri"
        p.font.size = Pt(14)
        p.font.color.rgb = DARK_SLATE
        p.space_after = Pt(10)


def add_kpi_card(slide, left, top, width, height, value, label, sublabel="", accent=TEAL):
    add_rect(slide, left, top, width, height, WHITE, BORDER, rounded=True)
    add_rect(slide, left, top, 0.10, height, accent, rounded=False)
    add_textbox(slide, left + 0.24, top + 0.18, width - 0.36, 0.55, value, size=26, bold=True, color=NAVY)
    add_textbox(slide, left + 0.24, top + 0.76, width - 0.36, 0.35, label, size=12, bold=True, color=accent)
    if sublabel:
        add_textbox(slide, left + 0.24, top + 1.08, width - 0.36, 0.32, sublabel, size=10, color=MUTED)


def add_fitted_image_card(slide, left, top, width, height, img_path, caption=""):
    add_rect(slide, left, top, width, height, WHITE, BORDER, rounded=True)
    p = Path(img_path)
    if not p.exists():
        add_textbox(slide, left + 0.3, top + height / 2 - 0.2, width - 0.6, 0.4, f"[Missing: {img_path}]", color=MUTED)
        return
    with Image.open(p) as im:
        iw, ih = im.size
    pad_x, pad_top, cap_h = 0.22, 0.20, 0.42 if caption else 0.18
    avail_w = width - 2 * pad_x
    avail_h = height - pad_top - cap_h
    scale = min(avail_w / iw, avail_h / ih)
    draw_w, draw_h = iw * scale, ih * scale
    img_x = left + (width - draw_w) / 2
    img_y = top + pad_top + (avail_h - draw_h) / 2
    slide.shapes.add_picture(str(p), Inches(img_x), Inches(img_y), width=Inches(draw_w), height=Inches(draw_h))
    if caption:
        add_textbox(
            slide, left + 0.2, top + height - 0.38, width - 0.4, 0.3,
            caption, size=10, color=MUTED, align=PP_ALIGN.CENTER,
        )


def add_styled_table(slide, left, top, width, height, headers, rows, highlight_row=1):
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = tbl_shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT

    for r_idx, row in enumerate(rows, start=1):
        is_win = r_idx == highlight_row
        bg = TEAL_BG if is_win else (WHITE if r_idx % 2 == 1 else ROW_ALT)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(12)
            p.font.bold = is_win
            p.font.color.rgb = TEAL if (is_win and c_idx == 0) else DARK_SLATE
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT


def build_technical_deck():
    prs = make_prs()

    # Slide 1: Title
    add_title_slide(
        prs,
        "Technical Architecture & Results",
        "Fair & Explainable Bank Account Fraud Detection",
        "Out-of-Time Validation, Gradient Boosting, SHAP & Fairlearn Auditing on 1M Applications",
        "Nada995  |  github.com/Nada995/bank-account-fraud-detection  |  Dataset: NeurIPS 2022 BAF",
    )

    # Slide 2: Problem Framing & Temporal Split
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s2, "Step 1: Problem Framing", "Leakage-Free Temporal Fraud Detection", 2)
    add_kpi_card(s2, 0.65, 1.45, 2.85, 1.45, "1,000,000", "Total Applications", "32 raw columns, 0 duplicates", NAVY)
    add_kpi_card(s2, 3.71, 1.45, 2.85, 1.45, "1.1029%", "Fraud Base Rate", "Extreme class imbalance", RED_ACCENT)
    add_kpi_card(s2, 6.77, 1.45, 2.85, 1.45, "Months 0–4", "Training Split", "675,666 rows | 6,740 fraud", TEAL)
    add_kpi_card(s2, 9.83, 1.45, 2.85, 1.45, "Months 6–7", "Out-of-Time Test", "Month 5 used for validation", SKY)
    add_bullets_in_card(s2, 0.65, 3.15, 5.9, 3.65, "ML & Validation Design", [
        "Supervised Binary Classification predicting fraud_bool under temporal drift.",
        "Strict out-of-time split avoids future-to-past data leakage.",
        "Imputers, scalers, and OHE fit strictly on Training Months 0–4.",
        "Class imbalance handled via scale_pos_weight & balanced class weights.",
    ], NAVY)
    add_bullets_in_card(s2, 6.80, 3.15, 5.88, 3.65, "Success Metrics & Business KPI", [
        "Primary Metric: PR-AUC (sensitive to rare-class precision/recall).",
        "Operational Metric: Recall @ 5% FPR caps legitimate customer friction.",
        "Secondary Metrics: ROC-AUC & F2-Score (recall-weighted).",
        "Business KPI: Sum(TP * proposed_credit_limit) - (FP * $25 review cost).",
    ], TEAL)

    # Slide 3: Data Understanding & Sentinel Cleaning
    s3 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s3, "Step 2 & 3: Data Quality", "Sentinel Missingness & Temporal Drift", 3)
    add_bullets_in_card(s3, 0.65, 1.45, 5.5, 5.35, "Schema & Cleaning Pipeline", [
        "18 int64, 9 float64, 5 object categorical features (0 explicit NaNs).",
        "Negative sentinels (-1) encode missingness in address, bank, session, and device counts.",
        "intended_balcon_amount < 0 also flags missing transfer intent.",
        "Caution: credit_risk_score legitimately spans [-176, 387] and is preserved.",
        "Created binary *_is_missing flags before median imputation.",
    ], NAVY)
    add_fitted_image_card(
        s3, 6.4, 1.45, 6.28, 5.35,
        "reports/figures/eda_imbalance_and_drift.png",
        "Class Imbalance (1.1029% Fraud) & Monthly Prevalence Shift (Months 0–7)",
    )

    # Slide 4: Applied EDA
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s4, "Step 3: Applied EDA", "Risk Heterogeneity & Feature Correlations", 4)
    add_fitted_image_card(
        s4, 0.65, 1.45, 6.1, 5.35,
        "reports/figures/eda_categorical_fraud_rates.png",
        "Fraud Rate Disparities by Employment, Housing & Device OS",
    )
    add_fitted_image_card(
        s4, 6.95, 1.45, 5.73, 5.35,
        "reports/figures/eda_correlation_heatmap.png",
        "Correlation Matrix (Top 14 Features Correlated with Fraud)",
    )

    # Slide 5: Feature Engineering, Selection & PCA
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s5, "Step 3: Feature Engineering", "Domain Signals, Mutual Info & PCA", 5)
    add_bullets_in_card(s5, 0.65, 1.45, 5.7, 5.35, "61 Model Features After Preprocessing", [
        "velocity_spike_6h_24h & velocity_spike_24h_4w capture sudden burst attacks.",
        "credit_to_income_ratio measures requested limit relative to income decile.",
        "address_tenure_ratio & valid_phone_count quantify identity stability.",
        "Feature Selection: Mutual Information scores exported to top20_mutual_info.csv.",
        "PCA Justification: Linear PCA discards non-linear interactions; full engineered features retained for GBDTs.",
    ], TEAL)
    add_fitted_image_card(
        s5, 6.6, 1.45, 6.08, 5.35,
        "reports/figures/pca_variance.png",
        "Cumulative Explained Variance Across Top 20 Principal Components",
    )

    # Slide 6: Model Benchmarking
    s6 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s6, "Step 4: Modeling & Evaluation", "XGBoost Outperforms Across All Metrics", 6)
    headers = ["Model", "Val PR-AUC", "Test PR-AUC", "ROC-AUC", "Recall@5%FPR", "F2", "Net Savings"]
    rows = [
        ["XGBoost (Winner)", "0.1878", "0.1784", "0.8847", "52.36%", "0.3260", "$1,179,225"],
        ["Logistic Regression", "0.1563", "0.1601", "0.8818", "49.90%", "0.3116", "$1,152,735"],
        ["LightGBM", "0.1595", "0.1505", "0.8748", "49.31%", "0.3081", "$1,114,220"],
        ["Random Forest", "0.1266", "0.1310", "0.8623", "45.52%", "0.2857", "$1,049,130"],
    ]
    add_styled_table(s6, 0.65, 1.45, 12.03, 2.35, headers, rows, highlight_row=1)
    add_fitted_image_card(
        s6, 0.65, 4.0, 5.8, 2.85,
        "reports/figures/pr_curve.png",
        "Out-of-Time Precision-Recall Curves (Test Months 6–7)",
    )
    add_bullets_in_card(s6, 6.7, 4.0, 5.98, 2.85, "Key Benchmarking Takeaways", [
        "XGBoost (hist) wins with 0.1784 PR-AUC & 0.8847 ROC-AUC.",
        "Catches 52.36% of fraud at 5% FPR (threshold = 0.6719).",
        "Delivers +$26,490 uplift over Logistic Regression baseline.",
        "All artifacts & configs persisted in models/ for reproducibility.",
    ], NAVY)

    # Slide 7: Explainability (SHAP)
    s7 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s7, "Step 5: Explainability", "Global Feature Attribution via SHAP", 7)
    add_bullets_in_card(s7, 0.65, 1.45, 5.3, 5.35, "Interpreting XGBoost Decisions", [
        "Computed TreeExplainer SHAP values on 2,000 out-of-time test records.",
        "Identifies top global fraud drivers across risk score, device OS, session behavior, and credit limit.",
        "Provides per-applicant feature contributions for adverse-action transparency.",
        "Feeds directly into src/genai_explainer.py for analyst memos.",
    ], SKY)
    add_fitted_image_card(
        s7, 6.2, 1.45, 6.48, 5.35,
        "reports/figures/shap_summary.png",
        "SHAP Beeswarm Summary Plot (Top 15 Features on Test Cohort)",
    )

    # Slide 8: Bias & Fairness Audit
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s8, "Step 5: Ethical AI Audit", "Disparate False Alarms Detected Across Age", 8)
    add_kpi_card(s8, 0.65, 1.45, 2.85, 1.45, "11.59%", "Age >= 50 FPR", "3.1x higher than Age < 50", RED_ACCENT)
    add_kpi_card(s8, 3.71, 1.45, 2.85, 1.45, "3.72%", "Age < 50 FPR", "TPR: 44.63% | Sel: 4.18%", TEAL)
    add_kpi_card(s8, 6.77, 1.45, 2.85, 1.45, "0.3158", "Disparate Impact", "Below 0.80 fairness rule", AMBER)
    add_kpi_card(s8, 9.83, 1.45, 2.85, 1.45, "0.2261", "Equalized Odds Diff", "Pre-mitigation disparity", RED_ACCENT)
    add_bullets_in_card(s8, 0.65, 3.15, 5.9, 3.65, "Subgroup Audit Findings", [
        "Age >= 50 receives 13.22% selection rate vs 4.18% for Age < 50.",
        "Older legitimate applicants suffer 3x more false rejections.",
        "Employment status disparities logged to fairness_by_employment_status.csv.",
        "Single global threshold cannot satisfy error-rate parity.",
    ], AMBER)
    add_fitted_image_card(
        s8, 6.80, 3.15, 5.88, 3.65,
        "reports/figures/eda_age_fraud_rate.png",
        "Underlying Fraud Rate Distribution by Age Decade",
    )

    # Slide 9: Mitigation & Limitations
    s9 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s9, "Step 5: Mitigation & Limits", "ThresholdOptimizer Analysis & Limitations", 9)
    add_bullets_in_card(s9, 0.65, 1.45, 5.9, 5.35, "ThresholdOptimizer (Equalized Odds)", [
        "Applied Fairlearn ThresholdOptimizer on Validation Month 5.",
        "Equalized Odds Diff dropped from 0.2261 down to 0.0016.",
        "Critical Finding: Default objective='accuracy_score' collapsed TPR to 0.0016 due to 1.1% class imbalance.",
        "Recommended Production Fix: Use objective='balanced_accuracy_score' or group-specific 5% FPR thresholds.",
    ], TEAL)
    add_bullets_in_card(s9, 6.80, 1.45, 5.88, 5.35, "Model & Data Limitations", [
        "Imbalance Scaling: scale_pos_weight shifts raw probabilities upward; calibrated cutoffs required.",
        "Temporal Drift: Monthly shifts require automated PSI & PR-AUC drift checks.",
        "Synthetic Provenance: BAF Base.csv is privacy-synthesized; recalibrate on live bank traffic.",
        "Proxy Leakage: Housing & credit limit correlate with age even if age is dropped.",
    ], AMBER)

    # Slide 10: MLOps, CI & GenAI Bonus
    s10 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s10, "Steps 7–9: MLOps & GenAI", "Production API, CI/CD & Investigator Copilot", 10)
    add_bullets_in_card(s10, 0.65, 1.45, 3.85, 5.35, "Open-Source Repository", [
        "Modular src/, configs/, tests/, models/, reports/ layout.",
        "YAML-driven hyperparameters & saved preprocessor.",
        "Reproducible requirements.txt & clean commit history.",
    ], NAVY)
    add_bullets_in_card(s10, 4.74, 1.45, 3.85, 5.35, "FastAPI & GitHub CI", [
        "Dockerized REST API (/health, /predict) using calibrated cutoff 0.6719.",
        "Automated flake8 linting & pytest unit tests on every push.",
        "Instant rollback via versioned Docker image tags.",
    ], TEAL)
    add_bullets_in_card(s10, 8.83, 1.45, 3.85, 5.35, "GenAI Analyst Extension", [
        "src/genai_explainer.py formats top per-case SHAP values into LLM prompts.",
        "Generates concise 3-bullet plain-English fraud memos.",
        "Speeds up analyst triage & compliance documentation.",
    ], SKY)

    prs.save("reports/Technical_Deck.pptx")


def build_business_deck():
    prs = make_prs()

    # Slide 1: Title
    add_title_slide(
        prs,
        "Executive Risk & Strategy Brief",
        "Stopping Account-Opening Fraud Fairly & Profitably",
        "Capturing 52.36% of Onboarding Fraud While Keeping Legitimate Customer Friction Below 5%",
        "Nada995  |  Retail Banking Risk Analytics  |  Capstone Project",
    )

    # Slide 2: Executive Summary
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s2, "Executive Summary", "Higher Fraud Capture, Lower Friction, Fair Decisions", 2)
    add_kpi_card(s2, 0.65, 1.45, 3.85, 1.55, "$1.18M", "Projected Net Savings", "Test Months 6–7 ($1,179,225)", TEAL)
    add_kpi_card(s2, 4.74, 1.45, 3.85, 1.55, "52.36%", "Fraud Caught Early", "At <=5% false-alarm ceiling", NAVY)
    add_kpi_card(s2, 8.83, 1.45, 3.85, 1.55, "+$26,490", "Uplift Over Baseline", "Beats linear scoring model", SKY)
    add_bullets_in_card(s2, 0.65, 3.25, 12.03, 3.55, "Strategic Takeaways for Leadership", [
        "Account-opening fraud represents 1.10% of applications (~11,029 cases in 1M records) but drives substantial credit exposure.",
        "Our XGBoost AI engine scores every application in milliseconds at onboarding—approving 95%+ of genuine customers instantly.",
        "Built-in SHAP reason codes and Fairlearn age-group auditing ensure regulatory readiness before production launch.",
    ], NAVY)

    # Slide 3: The Business Challenge
    s3 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s3, "Business Context", "The Cost Trade-Off Between Missed Fraud & Friction", 3)
    add_bullets_in_card(s3, 0.65, 1.45, 5.7, 5.35, "Why Static Rules Fall Short", [
        "Needle in a Haystack: 98.9% of applicants are legitimate; only 1.1% are fraud.",
        "False Negatives: Missed fraudsters gain immediate credit limits ($200–$2,000+).",
        "False Positives: Blocking genuine customers loses lifetime value & adds $25/case review cost.",
        "Shifting Tactics: Fraud rates fluctuate month-to-month across channels and devices.",
    ], RED_ACCENT)
    add_fitted_image_card(
        s3, 6.6, 1.45, 6.08, 5.35,
        "reports/figures/eda_imbalance_and_drift.png",
        "1.10% Fraud Prevalence & Monthly Shift Across 8 Months",
    )

    # Slide 4: Proposed AI Solution
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s4, "Solution Architecture", "Automated Onboarding Risk Triage", 4)
    add_bullets_in_card(s4, 0.65, 1.45, 3.85, 5.35, "1. Real-Time Signal Checks", [
        "Evaluates application velocity (6h / 24h / 4w spikes).",
        "Assesses credit history, phone validity & device patterns.",
        "Handles incomplete profiles without rejecting good users.",
    ], NAVY)
    add_bullets_in_card(s4, 4.74, 1.45, 3.85, 5.35, "2. Calibrated Risk Routing", [
        "95%+ of genuine applicants receive instant approval.",
        "High-risk applications (score >= 0.6719) route to Fraud Ops.",
        "Reduces wasted manual reviews at $25 per case.",
    ], TEAL)
    add_bullets_in_card(s4, 8.83, 1.45, 3.85, 5.35, "3. Human-in-the-Loop", [
        "Fraud analysts receive plain-English top risk reasons.",
        "Feedback from confirmed reviews feeds monthly retraining.",
        "Dockerized API integrates cleanly with onboarding apps.",
    ], SKY)

    # Slide 5: Financial ROI Comparison
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s5, "Financial Impact", "Model ROI on Out-of-Time Test Cohort (Months 6–7)", 5)
    headers = ["Scoring Approach", "Fraud Caught (Recall@5%FPR)", "Net Fraud Savings", "Relative to Winner"]
    rows = [
        ["XGBoost (Recommended)", "52.36%", "$1,179,225.00", "Best Net ROI"],
        ["Logistic Regression (Linear)", "49.90%", "$1,152,735.00", "-$26,490.00"],
        ["LightGBM", "49.31%", "$1,114,220.00", "-$65,005.00"],
        ["Random Forest", "45.52%", "$1,049,130.00", "-$130,095.00"],
    ]
    add_styled_table(s5, 0.65, 1.45, 12.03, 2.55, headers, rows, highlight_row=1)
    add_bullets_in_card(s5, 0.65, 4.25, 12.03, 2.55, "ROI Methodology & Operational Takeaway", [
        "Net Savings = Sum of credit limit exposure saved on true fraud detections minus $25 manual review cost per false alarm.",
        "Upgrading from a standard linear scorecard to XGBoost captures +2.46 percentage points more fraud with zero extra false alarms.",
    ], TEAL)

    # Slide 6: Subgroup Risk Insights
    s6 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s6, "Risk Intelligence", "Where Onboarding Risk Concentrates", 6)
    add_bullets_in_card(s6, 0.65, 1.45, 5.4, 5.35, "Actionable Channel & Segment Signals", [
        "Fraud risk varies sharply by device operating system, housing status, and employment profile.",
        "Velocity spikes and shared email/DOB patterns distinguish synthetic identities from genuine applicants.",
        "Machine learning adapts across all 61 risk signals simultaneously rather than relying on brittle single-variable rules.",
    ], NAVY)
    add_fitted_image_card(
        s6, 6.3, 1.45, 6.38, 5.35,
        "reports/figures/eda_categorical_fraud_rates.png",
        "Fraud Prevalence Across Employment, Housing & Device OS",
    )

    # Slide 7: Explainability & Regulatory Compliance
    s7 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s7, "Transparency", "Audit-Ready Explanations for Compliance & Ops", 7)
    add_bullets_in_card(s7, 0.65, 1.45, 5.5, 5.35, "No Black-Box Declines", [
        "Every flagged application includes exact feature drivers (SHAP reason codes).",
        "Supports Fair Lending & Adverse Action notice requirements.",
        "Optional GenAI Copilot translates risk scores into 3-bullet plain-English analyst briefs.",
        "Cuts investigation time per queued application.",
    ], SKY)
    add_fitted_image_card(
        s7, 6.4, 1.45, 6.28, 5.35,
        "reports/figures/shap_summary.png",
        "Top Global Drivers Behind XGBoost Fraud Scores",
    )

    # Slide 8: Ethical AI & Fair Lending Governance
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s8, "Ethical AI & Fairness", "Protecting Older Applicants From Unfair Friction", 8)
    add_kpi_card(s8, 0.65, 1.45, 3.85, 1.45, "3.1x", "Higher False Alarms (50+)", "11.59% FPR vs 3.72% (<50)", RED_ACCENT)
    add_kpi_card(s8, 4.74, 1.45, 3.85, 1.45, "0.3158", "Disparate Impact Ratio", "Flagged below 0.80 standard", AMBER)
    add_kpi_card(s8, 8.83, 1.45, 3.85, 1.45, "0.2261 -> 0.0016", "Equalized Odds Gap", "Measured via Fairlearn audit", TEAL)
    add_bullets_in_card(s8, 0.65, 3.15, 12.03, 3.65, "Governance Action Plan", [
        "Our proactive bias audit uncovered that a single cutoff disproportionately flags legitimate applicants aged 50+.",
        "We also benchmarked subgroup error rates across employment statuses to prevent unintended socioeconomic exclusion.",
        "Deployment Mandate: Apply fairness-calibrated group thresholds (balanced-accuracy Equalized Odds) before go-live.",
    ], TEAL)

    # Slide 9: Risks & Mitigations
    s9 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s9, "Risk Management", "Key Implementation Risks & Controls", 9)
    add_bullets_in_card(s9, 0.65, 1.45, 3.85, 5.35, "1. Concept Drift", [
        "Risk: Fraudsters evolve tactics over time (observed monthly drift).",
        "Control: Automated weekly PR-AUC & FPR alerts + scheduled monthly retraining.",
    ], AMBER)
    add_bullets_in_card(s9, 4.74, 1.45, 3.85, 5.35, "2. Synthetic Training Data", [
        "Risk: Public BAF dataset is CTGAN-synthesized for privacy.",
        "Control: Shadow-score live bank traffic & recalibrate cutoffs prior to blocking.",
    ], NAVY)
    add_bullets_in_card(s9, 8.83, 1.45, 3.85, 5.35, "3. Operational Resilience", [
        "Risk: API latency or model outage during peak onboarding.",
        "Control: Containerized FastAPI + instant rollback to legacy rule engine.",
    ], TEAL)

    # Slide 10: 90-Day Rollout Roadmap
    s10 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(s10, "Execution Plan", "90-Day Phased Production Rollout", 10)
    add_bullets_in_card(s10, 0.65, 1.45, 3.85, 5.35, "Days 1–30: Shadow Mode", [
        "Deploy FastAPI scoring service behind existing rules.",
        "Zero customer impact while collecting live calibration data.",
        "Validate latency, logging, and SHAP reason codes.",
    ], NAVY)
    add_bullets_in_card(s10, 4.74, 1.45, 3.85, 5.35, "Days 31–60: 20% A/B Pilot", [
        "Route 20% of onboarding traffic through XGBoost + fairness thresholds.",
        "Measure real Net Savings & analyst review turnaround.",
        "Tune threshold with Fraud Ops feedback.",
    ], TEAL)
    add_bullets_in_card(s10, 8.83, 1.45, 3.85, 5.35, "Days 61–90: Full Scale", [
        "Expand to 100% traffic with continuous fairness monitoring.",
        "Enable monthly automated retraining & CI validation gates.",
        "Quarterly Executive & Compliance fairness audit.",
    ], SKY)

    prs.save("reports/Business_Deck.pptx")


if __name__ == "__main__":
    Path("reports").mkdir(exist_ok=True)
    build_technical_deck()
    build_business_deck()
    print("Saved themed reports/Technical_Deck.pptx and reports/Business_Deck.pptx")
