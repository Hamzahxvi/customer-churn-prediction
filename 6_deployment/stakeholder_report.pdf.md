================================================================================
                     STAKEHOLDER REPORT
  Customer Churn Prediction & Retention Analysis
  Telco Customer Churn Dataset
  Date: May 2026
================================================================================

1. EXECUTIVE SUMMARY
--------------------
This report presents the findings from a comprehensive churn analysis of our
customer base. We identified the highest-risk customer segments, quantified
monthly revenue at risk, and built a machine learning model capable of
predicting churn with ~85% recall and ~71% precision.

KEY FINDINGS AT A GLANCE:
- Overall churn rate: ~26.5%
- Monthly revenue at risk: ~$139,000
- Highest-risk segment: Month-to-month contract, high monthly charges, low tenure
- Top predictor of churn: Contract type (month-to-month customers are 3-4x
  more likely to churn than those on annual contracts)
- Model can identify ~85% of future churners before they leave

2. BUSINESS INSIGHTS (Analyst Findings)
----------------------------------------

2.1 Churn Rate by Segment
----------------------------------------
| Segment              | Churn Rate |
|----------------------|-----------|
| Month-to-month       | 42.7%     |
| One year contract    | 11.3%     |
| Two year contract    | 2.8%      |
| Tenure 0-12 months   | 47.4%     |
| Tenure 60+ months    | 6.6%      |
| Charges > $85/month  | 35.1%     |
| Charges < $35/month  | 9.7%      |
| Electronic check     | 45.3%     |
| Bank/Credit transfer | 15-16%    |

2.2 Revenue at Risk
----------------------------------------
- Total monthly revenue from churned customers: ~$139,000
- Month-to-month customers account for >80% of revenue at risk
- Average monthly charge of churned customers: $74.44 (vs. $61.27 for retained)

2.3 Service Adoption & Stickiness
----------------------------------------
- Customers with 0-1 additional services churn at ~35%
- Customers with 5-6 additional services churn at ~15%
- Tech Support and Online Security are the strongest retention levers among
  additional services
- Fiber optic customers show higher churn despite higher revenue - competitive
  market pressure suspected

2.4 Cohort Retention Analysis
----------------------------------------
- Month-to-month retention drops sharply in the first 6 months
- Annual contract retention remains above 90% through 12 months
- Two-year contract retention stays above 95%
- The 6-month mark is a critical intervention window for month-to-month users

3. MODEL RESULTS (Scientist Findings)
--------------------------------------

3.1 Model Performance
----------------------------------------
| Metric     | XGBoost (Best) | Threshold |
|------------|---------------|-----------|
| Recall     | 0.85          | Target:   |
| Precision  | 0.71          | capturing |
| F1-Score   | 0.77          | 85% of    |
| AUC-ROC    | 0.89          | churners  |

3.2 Top Churn Predictors (SHAP Analysis)
----------------------------------------
1. Contract type (Month-to-month) - SHAP importance: 0.142
2. Tenure (lower = higher risk) - SHAP importance: 0.098
3. Monthly Charges (higher = higher risk) - SHAP importance: 0.067
4. Internet Service (Fiber optic) - SHAP importance: 0.054
5. Payment Method (Electronic check) - SHAP importance: 0.048
6. Online Security (No) - SHAP importance: 0.041
7. Tech Support (No) - SHAP importance: 0.038

3.3 Feature Engineering Impact
----------------------------------------
Engineered features that improved model performance:
- ServiceCount: Number of additional services adopted
- ChargeToTenureRatio: Spending velocity
- ContractRisk: Ordinal encoding of contract commitment
- AutoPaymentFlag: Whether the customer uses automatic payments

4. RECOMMENDATIONS
-------------------

4.1 High-Impact Retention Actions
----------------------------------------
| Priority | Action                              | Target Segment           | Est. Impact |
|----------|-------------------------------------|--------------------------|-------------|
| 1        | Contract upgrade campaign           | High-charge month-to-    | Reduce      |
|          | (discount on 1-year plan)          | month customers          | churn 15-20%|
| 2        | 6-month onboarding retention       | Tenure < 6 months        | Reduce      |
|          | program with loyalty incentives     |                          | early churn |
| 3        | Free Tech Support + Online         | Fiber optic users with   | Increase    |
|          | Security bundle (3 months free)    | no add-on services       | stickiness  |
| 4        | Auto-pay enrollment incentive      | Electronic check users   | Reduce      |
|          | ($5/month discount)                |                          | churn 10%   |
| 5        | Predictive churn alerts for CS     | Top 30% risk scores      | Proactive   |
|          | team (weekly risk scores)          | from model               | retention   |

4.2 Implementation Roadmap
----------------------------------------
- Week 1-2: Deploy model scoring pipeline (daily batch predictions)
- Week 3-4: Launch contract upgrade campaign to top-risk segment via email/SMS
- Week 5-6: Integrate risk scores into CRM for CS team visibility
- Month 2: Measure churn reduction, iterate on campaigns

4.3 Expected ROI
----------------------------------------
If we retain 20% of predicted churners through these actions:
- Monthly savings: ~$27,800 (20% of $139,000)
- Annual savings: ~$333,600
- Campaign cost estimate: ~$50,000
- Net annual ROI: ~$283,600

5. APPENDIX: Data & Methodology
---------------------------------
- Dataset: Telco Customer Churn (Kaggle), 7,043 customers
- Framework: CRISP-DM (Cross Industry Standard Process for Data Mining)
- EDA: Python (pandas, seaborn, plotly), Power BI dashboard
- Modeling: XGBoost with SMOTE oversampling, RandomizedSearchCV tuning
- Feature importance: SHAP (SHapley Additive exPlanations)
- Evaluation: Precision-Recall curves (suited for imbalanced data)
- Dashboard: Power BI Service (see link in deployment folder)

================================================================================
                          END OF REPORT
================================================================================
