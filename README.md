# Final Submission — Credit Rating Prediction & Financial Fraud Detection

An integrated machine learning framework using publicly available SEC EDGAR data.

---

## Folder Structure

```
FINAL_SUBMISSION/
├── CODE/
│   ├── module1_credit_rating.py     ← Module 1 training (run first)
│   └── module2_fraud_detection.py   ← Module 2 training (run second)
├── DATA/
│   ├── module1_data.csv             ← 1,845 rated firm-years (Module 1 input)
│   └── module2_data.csv             ← 2,344 firm-years (Module 2 input)
└── OUTPUTS/
    ├── module1_predictions.csv
    ├── module1_results.csv
    ├── module1_feature_importance.csv
    ├── module1_performance.png
    ├── module2_predictions.csv
    ├── module2_results.csv
    ├── module2_feature_importance.csv
    └── module2_performance.png
```

---

## How to Run

```bash
cd FINAL_SUBMISSION
python3 CODE/module1_credit_rating.py
python3 CODE/module2_fraud_detection.py
```

Required packages: numpy, pandas, scikit-learn, xgboost, mord, matplotlib, shap (optional).

---

## Module 1 — Credit Rating Prediction

**Task**: Predict S&P numeric credit rating (1=AAA through 22=D) from financial and macro variables.

**Input**: `DATA/module1_data.csv` (1,845 firm-years, 585 firms, fiscal years 2011–2016, 28 columns)

**Features (25 total)**:
- Firm financials (8): log_assets, debt_to_assets, roa, net_margin, revenue_growth, earnings_growth, asset_growth, current_ratio
- Macro variables (11): dgs10, dgs3mo, baa_yield, aaa_yield, bbb_oas, vix, unrate, real_gdp_yoy, cpi_yoy, term_spread, baa_aaa_spread
- Sector dummies (6): consumer, energy, financials, healthcare, tech, utilities

**Models trained (firm-level 80/20 split, seed 42)**:
- Ridge Regression — linear baseline
- Random Forest — primary model, used for SHAP and predictions
- XGBoost — gradient-boosted benchmark
- Ordered Logistic Regression — structurally appropriate for ordinal target

**Final Results (Module 1)**:

| Model | RMSE | MAE | Acc ±1 notch | Acc ±2 notches |
|---|---|---|---|---|
| Ridge | 3.19 | 2.50 | 24.9% | 49.3% |
| **Random Forest** | **3.00** | **2.23** | 32.8% | 55.1% |
| XGBoost | 3.16 | 2.40 | 26.2% | 53.5% |
| **Ordered Logistic** | 3.10 | 2.39 | **41.5%** | **60.9%** |

---

## Module 2 — Financial Fraud Detection

**Task**: Binary classification — predict whether a firm-year is fraudulent.

**Input**: `DATA/module2_data.csv` (2,344 firm-years, 401 firms, 131 columns) including:
- All Module 1 predictions and SHAP values (rating gaps, prob_boundary)
- Beneish M-Score and component ratios
- Time-aware EDGAR fraud signals (restatements, late filings, auditor changes)
- 86 confirmed AAER fraud labels (`misreporting_flag=1`)
- 209 known fraud firm-years (`known_fraud_firm=1`)

**Models trained (firm-level 70/30 split, seed 42, leak-free pipeline)**:
- Isolation Forest — unsupervised anomaly detection
- XGBoost Classifier — supervised with class weighting (scale_pos_weight)
- PU Learning — 30-bag positive-unlabeled framework (Mordelet & Vert 2014)
- **Ensemble Meta-Learner** — logistic regression stacking all signals (FINAL MODEL)

**Final Results (Module 2)**:

| Model | AUC | F1 | F2 | MCC | Recall | Precision | Balanced Acc | Prec@Top-50 |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.51 | 0.29 | 0.51 | 0.11 | 0.99 | 0.17 | 0.54 | 0.16 |
| XGBoost | 0.76 | 0.40 | 0.58 | 0.29 | 0.84 | 0.26 | 0.70 | 0.38 |
| PU Learning | **0.77** | 0.37 | 0.55 | 0.24 | 0.81 | 0.24 | 0.66 | **0.44** |
| **Ensemble** | 0.76 | **0.43** | **0.60** | **0.33** | 0.81 | **0.30** | **0.72** | 0.38 |

**Recommended deployment model**: Ensemble Meta-Learner — best on F1, F2, MCC, Balanced Accuracy.

---

## Methodological Highlights

1. **Firm-level train/test splits** prevent temporal leakage (all years of a firm in same set)
2. **All preprocessing fit on training rows only** — median imputation, Isolation Forest fit, normalization
3. **PU Learning samples negatives only from training set**, scoring validation out-of-sample
4. **Time-aware EDGAR signals only** — no look-ahead bias (Item 4.02 restatements, NT 10-K late filings, etc.)
5. **PU Learning** accounts for unlabeled positives (some "clean" firms are undetected fraud)
6. **Balanced Accuracy** reported instead of raw accuracy to avoid the 84% trivial-baseline trap

---

## Literature Comparison

Our final Ensemble AUC of 0.76 places us competitively in the published fraud detection literature:

- **Above** Dechow et al. (2011) F-Score, AUC 0.72 (canonical AAER benchmark)
- **Above** Bao et al. (2020) RUSBoost, AUC 0.725 (modern Journal of Accounting Research benchmark)
- **At parity** with Perols (2011) best SVM, AUC 0.78
- **Below** Brown et al. (2020) LSTM + 10-K text features, AUC 0.84

We outperform canonical structured-data benchmarks using only public EDGAR data and no NLP features.

---

## Operating Point Justification

We deliberately chose the high-recall operating point (Recall 0.81, Precision 0.30) because in fraud detection a missed fraud case is materially more costly than a false alarm. Multiple precision-improvement experiments (neural networks, two-stage hard-negative mining, cost-sensitive learning) achieved Precision 0.60 only at Recall 0.16–0.31 — an unacceptable tradeoff for the deployment context.
