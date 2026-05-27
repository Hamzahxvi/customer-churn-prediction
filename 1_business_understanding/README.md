# Phase 1: Business Understanding

## Business Problem

A telecom company is experiencing customer churn at an unsustainable rate. Each lost customer represents recurring revenue loss, acquisition cost waste, and brand damage. The executive team needs to:

1. **Understand who is churning** and why
2. **Quantify the revenue impact** of current churn levels
3. **Predict which customers are likely to churn** before they leave
4. **Recommend targeted retention actions** backed by data

## Success Criteria

| Criterion | Threshold | Measurement |
|---|---|---|
| Churn Rate KPI | Establish baseline | % of customers who churned in period |
| Revenue at Risk | Quantify monthly | Sum of MonthlyCharges for churned customers |
| Prediction Recall | >= 0.80 | Proportion of actual churners correctly flagged |
| Prediction Precision | >= 0.65 | Proportion of flagged customers who actually churn |
| Actionable Insights | Top 3 drivers identified | SHAP feature importance |

## Business Questions

### Data Analyst Questions
- What is the overall churn rate?
- Which customer segments (by tenure, contract, monthly charges) have the highest churn?
- How does churn vary by service adoption (internet, streaming, security, etc.)?
- What is the monthly revenue lost to churn?
- How do retention curves differ across cohorts (contract type)?

### Data Scientist Questions
- Can we predict churn with sufficient accuracy to act before customers leave?
- Which features most strongly predict churn?
- What retention actions will yield the highest ROI?

## Stakeholders
- **VP of Customer Retention**: Needs churn drivers and predictive flags
- **Marketing Director**: Needs segment-level insights for campaigns
- **Product Team**: Needs service-adoption correlations to improve stickiness
- **Finance**: Needs revenue-at-risk estimates

## Deliverables
| Phase | Output |
|---|---|
| Data Understanding | EDA notebook with statistical summaries and visualizations |
| Data Preparation | Feature engineering script (reusable pipeline) |
| Modeling | Trained classifier with evaluation metrics |
| Evaluation | SHAP analysis, model comparison, business rules |
| Deployment | Power BI dashboard link, stakeholder PDF report |
