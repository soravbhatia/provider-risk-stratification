# Provider Risk Stratification
### MLP Neural Network — Medi-Cal Network Management

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)
![Healthcare](https://img.shields.io/badge/Domain-Provider%20Analytics-green)

---

## Business Problem

Provider Network Management needed to identify high-risk providers quarterly — outlier billing patterns, quality gaps, credentialing lapses, network adequacy issues. The manual process took **3 weeks and 1 FTE per quarter**.

## Solution

Automated ML pipeline using a Multi-Layer Perceptron (MLP) neural network trained on provider claims, utilization, HEDIS quality scores, and network data — producing a weekly risk scorecard.

## Results

| Metric | Value |
|--------|-------|
| Manual process time eliminated | 3 weeks/quarter |
| Pipeline cadence | Weekly automated |
| Earlier risk detection | 8 weeks sooner |
| Validation | Stratified 5-fold cross-validation |

## Key Technical Decisions

**Why MLP over logistic regression?**  
Provider risk is non-linear. High denial rate + low HEDIS + over-paneled PCP together signals risk in ways a linear model misses. MLP captures feature interactions automatically.

**Why stratified k-fold?**  
Only ~15% of providers are high-risk (imbalanced). Stratified folds ensure every fold has the same class distribution — prevents optimistic accuracy from class imbalance.

**Why optimize for recall over precision?**  
Missing a truly high-risk provider (false negative) = member harm.  
Flagging a low-risk provider (false positive) = unnecessary care manager call.  
The cost asymmetry means recall matters more.

## Features Used

| Feature | Why It Matters |
|---------|---------------|
| `avg_claim_value` | Outlier billing detection |
| `claims_per_member` | Over-utilization flag |
| `denial_rate` | Authorization quality signal |
| `hedis_score` | Quality performance |
| `er_referral_rate` | Appropriate care routing |
| `member_complaints` | Member experience |
| `credentialing_days_overdue` | Compliance risk |
| `pcp_panel_size` | Access adequacy |
| `specialty_referral_rate` | Utilization patterns |
| `avg_days_to_auth` | Care delay risk |

## Quick Start

```bash
pip install scikit-learn pandas numpy matplotlib shap jupyter

jupyter notebook provider_risk_stratification.ipynb
```

## Files

```
provider_risk_stratification/
├── provider_risk_stratification.ipynb   ← Full model pipeline
├── charts/
│   ├── feature_distributions.png        ← EDA
│   ├── model_performance.png            ← ROC + PR curves
│   └── shap_provider_risk.png          ← Feature importance
└── output/
    └── provider_risk_scorecard.csv      ← Weekly risk scores
```

## Data Note

All provider names are fictional Disney characters. No real NPI data or PHI is included.

## Author

**Sorav Bhatia** — Applied AI Scientist | Healthcare ML  
[Portfolio](https://huggingface.co/spaces/sb384/sorav-bhatia-portfolio)
