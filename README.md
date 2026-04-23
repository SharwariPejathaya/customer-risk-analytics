# Customer Risk & Retention Analytics Platform

**Author:** Sharwari Pejathaya | BITS Pilani, Hyderabad Campus  
**Stack:** Python · Scikit-Learn · XGBoost · LightGBM · SHAP · Streamlit

---

## Overview

An end-to-end machine learning platform combining **customer churn prediction** and **credit risk scoring** into a unified analytics dashboard. Built to demonstrate production-grade ML workflows — from feature engineering and model evaluation to SHAP explainability and business segmentation.

**Live Dashboard:** `streamlit run app.py`

---

## Problem Statement

Financial services firms face two intertwined challenges:

1. **Customer Churn** — Identifying customers likely to leave before they do, enabling proactive retention
2. **Credit Risk** — Scoring applicants by default probability to automate lending decisions

This platform solves both problems in a unified pipeline, then combines the signals to generate actionable customer segments for business strategy.

---

## Modules

### Module A — Churn Prediction
- Synthetic telecom churn dataset (5,000 customers, ~26% churn rate)
- Feature engineering: `charge_per_service`, `calls_per_tenure`, `is_new_customer`, `log_total_charges`
- Models: Logistic Regression (baseline), XGBoost, LightGBM
- Evaluation: ROC-AUC, Precision-Recall, Confusion Matrix, 5-fold CV
- Explainability: SHAP TreeExplainer — feature importance + beeswarm plots

### Module B — Credit Risk Scoring
- Synthetic loan application dataset (5,000 applicants, ~18% default rate)
- Feature engineering: `loan_to_income`, `payment_to_income`, `credit_score_bin`, `has_delinquency`
- Models: Logistic Regression, XGBoost, LightGBM
- Evaluation: ROC-AUC, **Gini coefficient**, Calibration curve, Score band analysis
- Output: Credit scorecard (300–850 scale) with band distribution

### Module C — Unified Risk Segmentation
Combines churn probability and credit score to produce four actionable segments:

| Segment | Profile | Action |
|---------|---------|--------|
| High Risk — Act Now | High churn + Low credit | Immediate outreach + credit review |
| Retain — Offer Discount | High churn + Good credit | Loyalty offer + contract upgrade |
| Monitor Credit | Low churn + Low credit | Credit counseling + limited access |
| Healthy — Cross-Sell | Low churn + Good credit | Premium upsell + referral program |

---

## Results

| Task | Best Model | AUC | Gini |
|------|-----------|-----|------|
| Churn Prediction | LightGBM | ~0.87 | — |
| Credit Risk | XGBoost | ~0.85 | ~0.70 |

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Core ML | `scikit-learn`, `xgboost`, `lightgbm` |
| Explainability | `shap` |
| Data | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Dashboard | `streamlit` |

---

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run Streamlit dashboard
streamlit run app.py

# Or run the notebook
jupyter notebook notebooks/customer_risk_analytics.ipynb
```

---

## Project Structure

```
risk_analytics/
├── app.py                                      # Streamlit dashboard
├── notebooks/
│   └── customer_risk_analytics.ipynb           # Full analysis notebook
├── requirements.txt
└── README.md
```

---

## Key Design Decisions

- **LightGBM over XGBoost** for churn: faster training, better handling of categorical features via one-hot encoding
- **Gini coefficient** reported alongside AUC for credit risk — standard industry metric in retail banking
- **SHAP TreeExplainer** chosen over permutation importance: model-consistent, locally faithful, faster on tree models
- **Stratified train-test split** to preserve class imbalance across both tasks
- **Calibration curves** included for credit scoring: probability estimates must be reliable for scorecard mapping
- **Feature engineering rationale**: ratio features (`charge_per_service`, `loan_to_income`) capture per-unit economics better than raw values

---

## Business Impact

- Churn model can flag ~85% of actual churners at a 40% probability threshold
- Credit scorecard segments applicants into 5 bands aligned with industry standard ranges (300–850)
- Unified segmentation enables targeted strategy across retention, credit, and cross-sell teams
