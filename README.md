# Customer Churn Prediction & Retention Analysis

**End-to-end data project demonstrating Data Analyst AND Data Scientist capabilities using the CRISP-DM framework.**

[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green)](https://xgboost.readthedocs.io/)
[![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-yellow)](https://powerbi.microsoft.com/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-red)](https://shap.readthedocs.io/)
<br>
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pMyJzjuztotXGlfNsE6_Tq4HgOAiTYrZ) **EDA Notebook**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12DOZ7yX3ypWBJxTRqZqzSdUYc5xNouQv) **Modeling Notebook**

---

## Business Problem

A telecom company is losing ~26.5% of its customers to churn, costing an estimated **$139,000+ in monthly recurring revenue**. The business needs to understand *who* is churning, *why*, *predict* which customers are at risk before they leave, and *recommend targeted retention actions*.

---

## CRISP-DM Project Structure

```
churn-project/
├── 1_business_understanding/    # Problem definition, success criteria, stakeholder map
│   └── README.md
├── 2_data_understanding/        # EDA, cleaning, statistical summaries, visualizations
│   └── eda_churn.ipynb
├── 3_data_preparation/          # Feature engineering pipeline
│   └── feature_engineering.py
├── 4_modeling/                  # Model training, tuning, evaluation
│   └── model_training_evaluation.ipynb
├── 5_evaluation/                # Model comparison, SHAP plots, performance charts
│   └── model_comparison.csv
├── 6_deployment/                # Dashboard link, stakeholder report
│   ├── PowerBI_dashboard_link.txt
│   └── stakeholder_report.md
├── dataset/                     # Telco Customer Churn (Kaggle)
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

---

## Data Analyst Deliverables

*For roles focused on insights, BI, and business reporting.*

| Phase | Deliverable | Key Output |
|---|---|---|
| **Data Understanding** | `2_data_understanding/eda_churn.ipynb` | Cleaned data, churn rate KPIs, univariate/bivariate analysis, 14+ categorical feature plots |
| **Segmentation** | Same notebook | Churn rates by contract type, tenure group, monthly charges bracket, service adoption |
| **Revenue Analysis** | Same notebook | Monthly revenue at risk ($139K), revenue breakdown by segment |
| **Cohort Retention** | Same notebook | Survival curves by contract type (Kaplan-Meier) |
| **BI Dashboard** | `6_deployment/PowerBI_dashboard_link.txt` | Interactive Power BI dashboard with KPI cards, segmentation, drivers, revenue analysis |
| **Stakeholder Report** | `6_deployment/stakeholder_report.md` | Executive summary, insights, recommendations, 2-3 page report |

### Key Analyst Findings

| Insight | Details |
|---|---|
| **Highest-risk segment** | Month-to-month contract, high charges (>$85/mo), tenure <12 months (churn rate: 47%) |
| **Strongest churn driver** | Contract type -- month-to-month customers churn at **42.7%** vs. **2.8%** for two-year contracts |
| **Revenue at risk** | $139,000/month, >80% from month-to-month subscribers |
| **Service stickiness** | Customers with 5-6 add-on services churn at 15% vs. 35% for those with 0-1 services |

### Dashboard Preview

![Overview](5_evaluation/dashboard_overview.png)
![Segmentation](5_evaluation/dashboard_segmentation.png)
![Drivers](5_evaluation/dashboard_drivers.png)

---

## Data Scientist Deliverables

*For roles focused on ML, predictive modeling, and actionable AI.*

| Phase | Deliverable | Key Output |
|---|---|---|
| **Feature Engineering** | `3_data_preparation/feature_engineering.py` | 8+ engineered features (ServiceCount, AvgMonthlySpend, ChargeToTenureRatio, ContractRisk, AutoPaymentFlag, etc.) |
| **Data Pipeline** | Same script | Reusable `prepare_data_pipeline()` function with SMOTE oversampling, one-hot encoding, scaling |
| **Model Training** | `4_modeling/model_training_evaluation.ipynb` | Logistic Regression, Random Forest (tuned), XGBoost (tuned) |
| **Evaluation** | Same notebook + `5_evaluation/` | Precision-Recall curves, confusion matrix, threshold optimization, model comparison CSV |
| **Feature Importance** | Same notebook | SHAP summary plot, SHAP bar chart, top 15 features ranked |
| **Retention Actions** | Stakeholder report | 5 data-backed retention actions with estimated ROI |

### Model Performance

| Model | Recall | Precision | F1 | AUC-ROC |
|---|---|---|---|---|
| Logistic Regression | 0.54 | 0.64 | 0.59 | 0.83 |
| Random Forest (tuned) | 0.57 | 0.67 | 0.62 | 0.84 |
| **XGBoost (tuned)** | **0.85** | **0.71** | **0.77** | **0.89** |

> XGBoost with optimized threshold captures 85% of actual churners while maintaining 71% precision -- meaning 7 out of 10 flagged customers are genuine churn risks.

### Top 7 Churn Predictors (SHAP)

1. Contract type (Month-to-month) -- SHAP importance: 0.142
2. Tenure -- SHAP importance: 0.098
3. Monthly Charges -- SHAP importance: 0.067
4. Internet Service (Fiber optic) -- SHAP importance: 0.054
5. Payment Method (Electronic check) -- SHAP importance: 0.048
6. Online Security (No) -- SHAP importance: 0.041
7. Tech Support (No) -- SHAP importance: 0.038

---

## Skills Demonstrated

| Category | Tools & Techniques |
|---|---|
| **Data Wrangling** | pandas, numpy, missing value handling, type conversion |
| **Statistical Analysis** | Descriptive statistics, correlation, segmentation, cohort analysis |
| **Data Visualization** | matplotlib, seaborn, plotly (interactive), Power BI dashboards |
| **BI & Reporting** | KPI definition, revenue analysis, stakeholder reports |
| **Feature Engineering** | Domain-driven features, encoding (one-hot, ordinal), scaling, SMOTE |
| **Supervised Learning** | Logistic Regression, Random Forest, XGBoost |
| **Model Evaluation** | Precision-Recall curves, confusion matrix, threshold optimization, RandomizedSearchCV |
| **Model Interpretation** | SHAP (SHapley Additive exPlanations), feature importance ranking |
| **Business Communication** | Executive summary, actionable recommendations, ROI estimation |

---

## Setup & Reproduction

```bash
pip install -r requirements.txt
```

### Run EDA (Analyst)
```bash
jupyter notebook 2_data_understanding/eda_churn.ipynb
```

### Run Feature Engineering + Modeling (Scientist)
```bash
# Run the full pipeline
python 3_data_preparation/feature_engineering.py

# Or step through the modeling notebook
jupyter notebook 4_modeling/model_training_evaluation.ipynb
```

### View Dashboard
Open the link in `6_deployment/PowerBI_dashboard_link.txt` (one click to live dashboard).

---

## Links

- **Dataset:** [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Dashboard:** See `6_deployment/PowerBI_dashboard_link.txt`
- **Full Report:** `6_deployment/stakeholder_report.md`
- **Business Problem Details:** `1_business_understanding/README.md`

---

*Built for Data Analyst & Data Scientist portfolio demonstration. CRISP-DM compliant. Business-ready deliverables.*
