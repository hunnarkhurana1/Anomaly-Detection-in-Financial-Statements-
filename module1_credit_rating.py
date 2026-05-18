"""
================================================================================
MODULE 1 — CREDIT RATING PREDICTION
================================================================================
Trains four regression models on 1,845 rated firm-years to predict the S&P
numeric credit rating (1=AAA through 22=D).

Models:
  - Ridge Regression          (linear baseline with L2 regularisation)
  - Random Forest Regressor   (primary model, used for SHAP)
  - XGBoost Regressor         (gradient boosted baseline)
  - Ordered Logistic (mord)   (structurally correct for ordinal target)

Plus an auxiliary Random Forest classifier for investment-grade probability.

Features (25):
  - 8 firm financials: log_assets, debt_to_assets, roa, net_margin,
    revenue_growth, earnings_growth, asset_growth, current_ratio
  - 11 macro variables: dgs10, dgs3mo, baa_yield, aaa_yield, bbb_oas,
    vix, unrate, real_gdp_yoy, cpi_yoy, term_spread, baa_aaa_spread
  - 6 sector dummies: sicgrp_consumer/energy/financials/healthcare/tech/utilities

Evaluation: Firm-level 80/20 split (all years of a firm go entirely into
train or test — prevents temporal leakage). Metrics: RMSE, MAE, accuracy
within 1 notch, accuracy within 2 notches.

Inputs:
  ../DATA/module1_data.csv

Outputs:
  ../OUTPUTS/module1_predictions.csv         (predictions + SHAP for all rows)
  ../OUTPUTS/module1_results.csv             (model comparison)
  ../OUTPUTS/module1_feature_importance.csv  (RF feature importance)
  ../OUTPUTS/module1_performance.png         (performance plot)

Run:
    python3 module1_credit_rating.py
================================================================================
"""

import os, logging, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
from mord import LogisticAT
try:
    import shap
    SHAP_AVAILABLE = True
except (ImportError, OSError):
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available — will skip SHAP value computation.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(SCRIPT_DIR, "..", "DATA")
OUT_DIR    = os.path.join(SCRIPT_DIR, "..", "OUTPUTS")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Configuration ─────────────────────────────────────────────────────────────
FEATURES = [
    'log_assets', 'debt_to_assets', 'roa', 'net_margin',
    'revenue_growth', 'earnings_growth', 'asset_growth', 'current_ratio',
    'dgs10', 'dgs3mo', 'baa_yield', 'aaa_yield', 'bbb_oas',
    'vix', 'unrate', 'real_gdp_yoy', 'cpi_yoy', 'term_spread', 'baa_aaa_spread',
    'sicgrp_consumer', 'sicgrp_energy', 'sicgrp_financials',
    'sicgrp_healthcare', 'sicgrp_tech', 'sicgrp_utilities',
]
TARGET = 'rating_numeric'
RANDOM_SEED = 42


def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    acc1 = np.mean(np.abs(y_pred - y_true) <= 1)
    acc2 = np.mean(np.abs(y_pred - y_true) <= 2)
    log.info(f"  {name:20s}  RMSE={rmse:.3f}  MAE={mae:.3f}  "
             f"Acc@1={acc1:.3f}  Acc@2={acc2:.3f}")
    return dict(model=name, rmse=rmse, mae=mae,
                acc_within_1=acc1, acc_within_2=acc2)


def main():
    log.info("=" * 70)
    log.info("MODULE 1 — CREDIT RATING PREDICTION")
    log.info("=" * 70)

    # ── Load data ────────────────────────────────────────────────────────────
    df = pd.read_csv(os.path.join(DATA_DIR, "module1_data.csv"))
    log.info(f"\nLoaded: {len(df)} rows, {df['cik'].nunique()} unique firms")
    log.info(f"Years: {df['fiscal_year'].min()}–{df['fiscal_year'].max()}")
    log.info(f"Rating range: {df[TARGET].min():.0f}–{df[TARGET].max():.0f}")

    # Drop rows missing target or any feature
    df_clean = df.dropna(subset=[TARGET] + FEATURES).copy()
    for col in [c for c in FEATURES if c.startswith('sicgrp_')]:
        df_clean[col] = df_clean[col].astype(int)
    log.info(f"After cleaning: {len(df_clean)} rows, {df_clean['cik'].nunique()} firms")

    # ── Firm-level 80/20 split ──────────────────────────────────────────────
    firms = df_clean['cik'].unique()
    np.random.seed(RANDOM_SEED)
    train_firms = np.random.choice(firms, size=int(0.8 * len(firms)), replace=False)
    train = df_clean[df_clean['cik'].isin(train_firms)]
    test  = df_clean[~df_clean['cik'].isin(train_firms)]
    log.info(f"\nTrain: {len(train)} rows ({train['cik'].nunique()} firms)")
    log.info(f"Test : {len(test)} rows ({test['cik'].nunique()} firms)")

    X_train = train[FEATURES].values; y_train = train[TARGET].values
    X_test  = test[FEATURES].values;  y_test  = test[TARGET].values
    X_full  = df_clean[FEATURES].values
    y_full  = df_clean[TARGET].values

    results = []

    # ── 1. Ridge Regression ──────────────────────────────────────────────────
    log.info("\n[1] Ridge Regression")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    X_full_sc  = scaler.transform(X_full)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_sc, y_train)
    pred_ridge_test = ridge.predict(X_test_sc)
    pred_ridge_full = ridge.predict(X_full_sc)
    results.append(evaluate("Ridge", y_test, pred_ridge_test))

    # ── 2. Random Forest Regressor (PRIMARY) ────────────────────────────────
    log.info("\n[2] Random Forest Regressor (primary)")
    rf = RandomForestRegressor(n_estimators=500, max_depth=10,
                               min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred_rf_test = rf.predict(X_test)
    pred_rf_full = rf.predict(X_full)
    results.append(evaluate("Random Forest", y_test, pred_rf_test))

    fi_df = pd.DataFrame({'feature': FEATURES, 'importance': rf.feature_importances_})
    fi_df = fi_df.sort_values('importance', ascending=False)
    fi_df.to_csv(os.path.join(OUT_DIR, "module1_feature_importance.csv"), index=False)
    log.info("\n  Top 8 features:")
    for _, r in fi_df.head(8).iterrows():
        log.info(f"    {r['feature']:25s}  {r['importance']:.4f}")

    # ── 3. XGBoost Regressor ─────────────────────────────────────────────────
    log.info("\n[3] XGBoost Regressor")
    xgb_model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                  random_state=RANDOM_SEED, verbosity=0)
    xgb_model.fit(X_train, y_train)
    pred_xgb_test = xgb_model.predict(X_test)
    pred_xgb_full = xgb_model.predict(X_full)
    results.append(evaluate("XGBoost", y_test, pred_xgb_test))

    # ── 4. Ordered Logistic Regression ──────────────────────────────────────
    log.info("\n[4] Ordered Logistic (mord)")
    train_classes = np.sort(np.unique(y_train.astype(int)))
    class_to_idx  = {c: i for i, c in enumerate(train_classes)}
    idx_to_class  = {i: c for c, i in class_to_idx.items()}
    y_train_idx   = np.array([class_to_idx[int(v)] for v in y_train])

    ologit = LogisticAT(alpha=1.0)
    ologit.fit(X_train_sc, y_train_idx)
    pred_ologit_test = np.array([idx_to_class[i] for i in ologit.predict(X_test_sc)]).astype(float)
    pred_ologit_full = np.array([idx_to_class[i] for i in ologit.predict(X_full_sc)]).astype(float)
    results.append(evaluate("Ordered Logit", y_test, pred_ologit_test))

    # ── 5. Investment Grade Classifier (auxiliary) ──────────────────────────
    log.info("\n[5] Investment Grade Classifier (auxiliary)")
    ig_label = (df_clean[TARGET] <= 10).astype(int).values
    ig_train = ig_label[df_clean['cik'].isin(train_firms).values]
    rf_clf = RandomForestClassifier(n_estimators=500, max_depth=10,
                                     min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1)
    rf_clf.fit(X_train, ig_train)
    prob_ig_full = rf_clf.predict_proba(X_full)[:, 1]

    # ── Compute SHAP values (using Random Forest) ───────────────────────────
    if SHAP_AVAILABLE:
        log.info("\n[6] Computing SHAP values for explainability")
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_full)
    else:
        log.info("\n[6] SHAP unavailable — skipping SHAP computation")
        shap_values = np.zeros((len(X_full), len(FEATURES)))

    # ── Build predictions output ────────────────────────────────────────────
    pred_df = df_clean[['cik','fiscal_year', TARGET]].copy().reset_index(drop=True)
    pred_df['predicted_rating_ridge']  = pred_ridge_full
    pred_df['predicted_rating_rf']     = pred_rf_full
    pred_df['predicted_rating_xgb']    = pred_xgb_full
    pred_df['predicted_rating_ologit'] = pred_ologit_full
    pred_df['rating_gap_rf']     = pred_df[TARGET] - pred_df['predicted_rating_rf']
    pred_df['rating_gap_ridge']  = pred_df[TARGET] - pred_df['predicted_rating_ridge']
    pred_df['rating_gap_ologit'] = pred_df[TARGET] - pred_df['predicted_rating_ologit']
    pred_df['gap_consensus'] = (pred_df['rating_gap_rf'] + pred_df['rating_gap_ridge']
                                 + pred_df['rating_gap_ologit']) / 3
    pred_df['prob_investment_grade'] = prob_ig_full
    pred_rf_rounded = np.round(pred_rf_full)
    pred_df['prob_boundary'] = (np.abs(pred_rf_rounded - 10) <= 1).astype(float)
    # Key SHAP values
    feature_idx = {f: i for i, f in enumerate(FEATURES)}
    for shap_name, feat in [('shap_roa','roa'), ('shap_log_assets','log_assets'),
                            ('shap_debt_to_assets','debt_to_assets'),
                            ('shap_net_margin','net_margin'),
                            ('shap_accruals','earnings_growth')]:
        pred_df[shap_name] = shap_values[:, feature_idx[feat]]

    pred_df.to_csv(os.path.join(OUT_DIR, "module1_predictions.csv"), index=False)
    log.info(f"\n  Saved predictions: {len(pred_df)} rows × {len(pred_df.columns)} cols")

    # ── Save model comparison ────────────────────────────────────────────────
    comp_df = pd.DataFrame(results)
    comp_df.to_csv(os.path.join(OUT_DIR, "module1_results.csv"), index=False)

    log.info(f"\n{'='*70}")
    log.info("MODULE 1 MODEL COMPARISON")
    log.info(f"{'='*70}")
    log.info(comp_df.to_string(index=False))

    # ── Performance plot ─────────────────────────────────────────────────────
    plt.rcParams.update({'font.family':'sans-serif','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle('Module 1 — Credit Rating Prediction', fontsize=15, fontweight='bold')
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    colors = ['#2563EB','#16A34A','#EA580C','#7C3AED']
    models = comp_df['model'].tolist()

    # RMSE
    ax = fig.add_subplot(gs[0,0])
    b = ax.bar(models, comp_df['rmse'], color=colors, edgecolor='white', linewidth=1.2, zorder=3)
    ax.set_title('RMSE (lower = better)', fontweight='bold'); ax.set_ylabel('RMSE (notches)')
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    for bar, v in zip(b, comp_df['rmse']):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
                f'{v:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right', fontsize=9)

    # MAE
    ax = fig.add_subplot(gs[0,1])
    b = ax.bar(models, comp_df['mae'], color=colors, edgecolor='white', linewidth=1.2, zorder=3)
    ax.set_title('MAE (lower = better)', fontweight='bold'); ax.set_ylabel('MAE (notches)')
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    for bar, v in zip(b, comp_df['mae']):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
                f'{v:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right', fontsize=9)

    # Notch accuracy
    ax = fig.add_subplot(gs[0,2])
    x = np.arange(len(models)); w = 0.35
    b1 = ax.bar(x-w/2, comp_df['acc_within_1']*100, w, color=colors, alpha=0.9, label='±1 notch', zorder=3)
    b2 = ax.bar(x+w/2, comp_df['acc_within_2']*100, w, color=colors, alpha=0.5, label='±2 notches', zorder=3)
    ax.set_title('Notch Accuracy (higher = better)', fontweight='bold'); ax.set_ylabel('%')
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=20, ha='right', fontsize=9)
    ax.yaxis.grid(True, alpha=0.4, zorder=0); ax.legend(fontsize=8)
    for bars, vals in [(b1, comp_df['acc_within_1']*100), (b2, comp_df['acc_within_2']*100)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
                    f'{v:.0f}', ha='center', va='bottom', fontsize=8)

    # Feature importance
    ax = fig.add_subplot(gs[1,:2])
    top10 = fi_df.head(10).sort_values('importance')
    ax.barh(top10['feature'], top10['importance'], color='#2563EB', edgecolor='white', zorder=3)
    ax.set_title('Top 10 Feature Importances (Random Forest)', fontweight='bold')
    ax.set_xlabel('Importance')
    ax.xaxis.grid(True, alpha=0.4, zorder=0)

    # Rating distribution
    ax = fig.add_subplot(gs[1,2])
    counts = df_clean[TARGET].value_counts().sort_index()
    bar_colors = ['#16A34A' if r <= 10 else '#DC2626' for r in counts.index]
    ax.bar(counts.index, counts.values, color=bar_colors, edgecolor='white', zorder=3)
    ax.axvline(x=10.5, color='black', linestyle='--', linewidth=1.5)
    ax.set_title('Rating Distribution', fontweight='bold')
    ax.set_xlabel('Rating (numeric)'); ax.set_ylabel('Count')
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    ig_p = mpatches.Patch(color='#16A34A', label='Investment Grade')
    hy_p = mpatches.Patch(color='#DC2626', label='High Yield')
    ax.legend(handles=[ig_p, hy_p], fontsize=8)

    plt.savefig(os.path.join(OUT_DIR, "module1_performance.png"), dpi=150, bbox_inches='tight')
    log.info(f"\n  Saved plot: module1_performance.png")
    log.info("\nDone.")


if __name__ == "__main__":
    main()
