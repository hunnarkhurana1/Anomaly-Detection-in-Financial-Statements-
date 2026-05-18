"""
================================================================================
MODULE 2 — FINANCIAL FRAUD DETECTION
================================================================================
Trains four classification models to detect fraudulent firm-years using
financial ratios, Beneish M-score, Module 1 outputs (rating gaps, SHAP), and
time-aware SEC EDGAR signals (8-K Item 4.02 restatements, NT 10-K late filings,
8-K Item 4.01 auditor changes, Form 4 insider trades).

Models:
  - Isolation Forest         (unsupervised anomaly detection)
  - XGBoost Classifier       (supervised, class-weighted)
  - PU Learning              (positive-unlabeled, 30-bag ensemble)
  - Ensemble Meta-Learner    (logistic regression stacking all signals) ← FINAL

Methodological controls (all leak-free):
  - Firm-level train/val split (no row-level leakage)
  - Median imputation fit on training rows only
  - Isolation Forest fit on training rows only
  - PU Learning samples negatives only from training set
  - Ensemble normalisation uses training-set statistics only

Metrics reported:
  AUC, AP, Precision, Recall, F1, F2, MCC, Balanced Accuracy, Precision@Top-50

Inputs:
  ../DATA/module2_data.csv     (includes Module 1 outputs + EDGAR signals merged)

Outputs:
  ../OUTPUTS/module2_predictions.csv         (scores for all firms)
  ../OUTPUTS/module2_results.csv             (final metric comparison)
  ../OUTPUTS/module2_feature_importance.csv  (XGBoost feature importance)
  ../OUTPUTS/module2_performance.png         (ROC + PR + bar chart)

Run:
    python3 module2_fraud_detection.py
================================================================================
"""

import os, logging, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score, fbeta_score,
                             matthews_corrcoef, balanced_accuracy_score,
                             roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve, confusion_matrix)
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(SCRIPT_DIR, "..", "DATA")
OUT_DIR    = os.path.join(SCRIPT_DIR, "..", "OUTPUTS")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_SEED = 42


# ══════════════════════════════════════════════════════════════════════════════
# PU LEARNING (Mordelet & Vert 2014, leak-free)
# ══════════════════════════════════════════════════════════════════════════════

def pu_learning(X, y, train_mask, n_bags=30, random_state=42):
    """Bagging-based Positive-Unlabeled Learning.
    Trains only on rows where train_mask=True. Scores validation rows
    out-of-sample by averaging all bag classifiers."""
    rng = np.random.RandomState(random_state)
    train_idx = np.where(train_mask)[0]
    val_idx   = np.where(~train_mask)[0]
    pos_idx   = np.array([i for i in train_idx if y[i] == 1])
    unlab_idx = np.array([i for i in train_idx if y[i] == 0])
    n_pos     = len(pos_idx)
    if n_pos == 0:
        return np.zeros(len(X))
    scores = np.zeros(len(X)); counts = np.zeros(len(X)); models_list = []
    for b in range(n_bags):
        neg_sample = rng.choice(unlab_idx, size=min(n_pos*5, len(unlab_idx)),
                                 replace=(n_pos*5 > len(unlab_idx)))
        bag_idx = np.concatenate([pos_idx, neg_sample])
        y_bag   = np.concatenate([np.ones(n_pos), np.zeros(len(neg_sample))])
        clf = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                 random_state=random_state+b, verbosity=0,
                                 eval_metric='logloss')
        clf.fit(X[bag_idx], y_bag); models_list.append(clf)
        oob = np.setdiff1d(unlab_idx, neg_sample)
        if len(oob) > 0:
            scores[oob] += clf.predict_proba(X[oob])[:,1]; counts[oob] += 1
        scores[pos_idx] += clf.predict_proba(X[pos_idx])[:,1]; counts[pos_idx] += 1
    if len(val_idx) > 0:
        for clf in models_list:
            scores[val_idx] += clf.predict_proba(X[val_idx])[:,1]; counts[val_idx] += 1
    return np.where(counts > 0, scores/counts, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_full(name, y_true, y_prob, target_recall=0.80, top_k=50):
    auc = roc_auc_score(y_true, y_prob)
    ap  = average_precision_score(y_true, y_prob)
    prec_arr, rec_arr, thresh = precision_recall_curve(y_true, y_prob)
    valid = rec_arr[:-1] >= target_recall
    best_thresh = thresh[np.where(valid)[0][np.argmax(prec_arr[:-1][valid])]] if valid.any() else thresh[0]
    pred = (y_prob >= best_thresh).astype(int)
    p   = precision_score(y_true, pred, zero_division=0)
    r   = recall_score(y_true, pred, zero_division=0)
    f1  = f1_score(y_true, pred, zero_division=0)
    f2  = fbeta_score(y_true, pred, beta=2, zero_division=0)
    mcc = matthews_corrcoef(y_true, pred)
    bal = balanced_accuracy_score(y_true, pred)
    top_idx = np.argsort(-y_prob)[:top_k]
    p_at_k = y_true[top_idx].sum() / top_k
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    log.info(f"  [{name:18s}]  AUC={auc:.3f}  F1={f1:.3f}  F2={f2:.3f}  "
             f"MCC={mcc:.3f}  P@{top_k}={p_at_k:.3f}  R={r:.3f}")
    return dict(model=name, auc=auc, ap=ap, precision=p, recall=r,
                f1=f1, f2=f2, mcc=mcc, balanced_accuracy=bal,
                prec_at_top50=p_at_k, threshold=best_thresh,
                TP=tp, FP=fp, TN=tn, FN=fn)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 70)
    log.info("MODULE 2 — FINANCIAL FRAUD DETECTION")
    log.info("=" * 70)

    # ── Load data ────────────────────────────────────────────────────────────
    df = pd.read_csv(os.path.join(DATA_DIR, "module2_data.csv"))
    log.info(f"\nLoaded: {len(df)} rows, {df['cik'].nunique()} CIKs")
    log.info(f"misreporting_flag=1 (AAER) : {(df['misreporting_flag']==1).sum()}")
    log.info(f"known_fraud_firm=1         : {(df['known_fraud_firm']==1).sum()}")
    log.info(f"restatement_within_2yr=1   : {(df['restatement_within_2yr']==1).sum()}")

    # Sector dummies → int
    for col in [c for c in df.columns if c.startswith('sicgrp_')]:
        df[col] = df[col].astype(str).map({'True':1,'False':0,'1':1,'0':0,
                                            '1.0':1,'0.0':0}).fillna(0).astype(int)

    # ── Firm-level train/val split ──────────────────────────────────────────
    fraud_ciks       = sorted(df[df['misreporting_flag']==1]['cik'].unique())
    known_fraud_ciks = sorted(df[df['known_fraud_firm']==1]['cik'].unique())
    all_fraud_ciks   = sorted(set(fraud_ciks) | set(known_fraud_ciks))
    clean_ciks       = sorted(set(df['cik'].unique()) - set(all_fraud_ciks))

    np.random.seed(RANDOM_SEED)
    val_fraud  = set(np.random.choice(all_fraud_ciks,
                     size=max(int(0.3*len(all_fraud_ciks)),1), replace=False))
    val_clean  = set(np.random.choice(clean_ciks,
                     size=min(len(val_fraud)*3, len(clean_ciks)), replace=False))
    val_ciks   = val_fraud | val_clean
    train_ciks = set(all_fraud_ciks).union(set(clean_ciks)) - val_ciks

    train_mask = df['cik'].isin(train_ciks).values
    val_mask   = df['cik'].isin(val_ciks).values
    label_col  = 'known_fraud_firm'
    y_all      = df[label_col].values

    log.info(f"\nTrain: {train_mask.sum()} rows, {y_all[train_mask].sum()} positives")
    log.info(f"Val  : {val_mask.sum()} rows, {y_all[val_mask].sum()} positives")

    # ── Feature set ─────────────────────────────────────────────────────────
    FEATURES = [
        # Core financial features
        'total_accruals_assets','ni_minus_ocf','earnings_smoothness',
        'roa_dev','net_margin_dev','accruals_dev',
        # Module 1 outputs
        'rating_gap_rf','gap_consensus','shap_roa','shap_accruals',
        'shap_log_assets','shap_debt_to_assets','shap_net_margin','prob_boundary',
        # Flag variables
        'flag_earnings_jump','flag_accruals_spike','flag_post_reversal',
        'debt_minus_earnings_growth','asset_minus_revenue_growth',
        'abnormal_margin_spike','suspicion_score',
        # Beneish ratios
        'beneish_m','beneish_flag','DSRI','GMI','AQI','SGI','LVGI','TATA',
        # Base financial ratios
        'roa','net_margin','debt_to_assets','current_ratio',
        'revenue_growth','earnings_growth','asset_growth','log_assets','roe',
        # EDGAR fraud signals (time-aware, leak-free)
        'restatement_within_2yr','auditor_changes_3yr',
        'late_filing_flag','insider_filing_count',
    ]
    feat_avail = [f for f in FEATURES if f in df.columns]
    log.info(f"\nFeatures: {len(feat_avail)}")

    # Median imputation using TRAINING ROWS ONLY (no leakage)
    col_medians = df.loc[train_mask, feat_avail].median()
    X_all = df[feat_avail].fillna(col_medians).values

    results = []

    # ── Track 1: Isolation Forest ────────────────────────────────────────────
    log.info("\n[Track 1] Isolation Forest")
    core_feat = ['total_accruals_assets','ni_minus_ocf','earnings_smoothness',
                 'roa_dev','net_margin_dev','accruals_dev','rating_gap_rf',
                 'gap_consensus','shap_roa','shap_accruals',
                 'flag_earnings_jump','flag_accruals_spike','flag_post_reversal',
                 'prob_boundary','restatement_within_2yr','late_filing_flag',
                 'auditor_changes_3yr','insider_filing_count']
    iso_feat = [f for f in core_feat if f in df.columns]
    iso_med  = df.loc[train_mask, iso_feat].median()
    X_iso    = df[iso_feat].fillna(iso_med).values
    iso = IsolationForest(contamination=0.1, random_state=RANDOM_SEED, n_jobs=-1)
    iso.fit(X_iso[train_mask])
    iso_scores = -iso.score_samples(X_iso)
    df['isolation_score'] = iso_scores
    results.append(evaluate_full("Isolation Forest", y_all[val_mask], iso_scores[val_mask]))

    # ── Track 2: XGBoost Classifier ─────────────────────────────────────────
    log.info("\n[Track 2] XGBoost Classifier")
    pos_w = max((y_all[train_mask]==0).sum() / max((y_all[train_mask]==1).sum(),1), 1)
    log.info(f"  scale_pos_weight: {pos_w:.1f}")
    xgb_model = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                    scale_pos_weight=pos_w, random_state=RANDOM_SEED,
                                    eval_metric='logloss', verbosity=0)
    xgb_model.fit(X_all[train_mask], y_all[train_mask])
    xgb_scores = xgb_model.predict_proba(X_all)[:,1]
    df['xgb_fraud_prob'] = xgb_scores
    results.append(evaluate_full("XGBoost", y_all[val_mask], xgb_scores[val_mask]))

    fi = pd.DataFrame({'feature': feat_avail, 'importance': xgb_model.feature_importances_})
    fi = fi.sort_values('importance', ascending=False)
    fi.to_csv(os.path.join(OUT_DIR, "module2_feature_importance.csv"), index=False)
    log.info("  Top 10 features:")
    for _, r in fi.head(10).iterrows():
        log.info(f"    {r['feature']:30s}  {r['importance']:.4f}")

    # ── Track 3: PU Learning ────────────────────────────────────────────────
    log.info("\n[Track 3] PU Learning (30 bags)")
    pu_scores = pu_learning(X_all, y_all, train_mask, n_bags=30, random_state=RANDOM_SEED)
    df['pu_score'] = pu_scores
    results.append(evaluate_full("PU Learning", y_all[val_mask], pu_scores[val_mask]))

    # ── Track 4: Ensemble Meta-Learner (FINAL MODEL) ────────────────────────
    log.info("\n[Track 4] Ensemble Meta-Learner (FINAL)")
    # Normalise signals using train-only statistics
    iso_mn, iso_mx = iso_scores[train_mask].min(), iso_scores[train_mask].max()
    iso_norm = (iso_scores - iso_mn)/(iso_mx - iso_mn + 1e-9)
    bm_mn, bm_mx = df.loc[train_mask,'beneish_m'].min(), df.loc[train_mask,'beneish_m'].max()
    bm_norm = (df['beneish_m'].fillna(0) - bm_mn)/(bm_mx - bm_mn + 1e-9)
    ss_mn, ss_mx = df.loc[train_mask,'suspicion_score'].min(), df.loc[train_mask,'suspicion_score'].max()
    ss_norm = (df['suspicion_score'].fillna(0) - ss_mn)/(ss_mx - ss_mn + 1e-9)
    gc_mn, gc_mx = df.loc[train_mask,'gap_consensus'].min(), df.loc[train_mask,'gap_consensus'].max()
    gc_norm = (df['gap_consensus'].fillna(0) - gc_mn)/(gc_mx - gc_mn + 1e-9)

    pb = df['prob_boundary'].fillna(0).values
    bf = df['beneish_flag'].fillna(0).values
    rs = df['restatement_within_2yr'].values
    lf = df['late_filing_flag'].values
    ac = df['auditor_changes_3yr'].values

    X_meta = np.column_stack([iso_norm, xgb_scores, bm_norm.values, pu_scores,
                                ss_norm.values, gc_norm.values, pb, bf, rs, lf, ac])
    scaler = StandardScaler()
    X_meta_train = scaler.fit_transform(X_meta[train_mask])
    X_meta_full  = scaler.transform(X_meta)
    meta = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000,
                                random_state=RANDOM_SEED)
    meta.fit(X_meta_train, y_all[train_mask])
    ens_scores = meta.predict_proba(X_meta_full)[:,1]
    df['ensemble_score'] = ens_scores
    results.append(evaluate_full("Ensemble", y_all[val_mask], ens_scores[val_mask]))

    sig_names = ['iso_norm','xgb_prob','beneish_norm','pu_score','suspicion_norm',
                 'gap_consensus_norm','prob_boundary','beneish_flag',
                 'restatement_within_2yr','late_filing_flag','auditor_changes_3yr']
    coef_df = pd.DataFrame({'signal': sig_names, 'coef': meta.coef_[0]}).sort_values('coef', ascending=False)
    log.info("\n  Ensemble signal weights:")
    for _, r in coef_df.iterrows():
        log.info(f"    {r['signal']:25s}  {r['coef']:+.3f}")

    # ── Save outputs ────────────────────────────────────────────────────────
    out_cols = ['cik','fiscal_year','company_name',
                'isolation_score','xgb_fraud_prob','pu_score','ensemble_score',
                'beneish_m','beneish_flag','suspicion_score',
                'misreporting_flag','known_fraud_firm',
                'rating_gap_rf','gap_consensus',
                'restatement_within_2yr','auditor_changes_3yr',
                'late_filing_flag','insider_filing_count']
    out_avail = [c for c in out_cols if c in df.columns]
    df[out_avail].to_csv(os.path.join(OUT_DIR, "module2_predictions.csv"), index=False)

    comp = pd.DataFrame(results)
    comp.to_csv(os.path.join(OUT_DIR, "module2_results.csv"), index=False)
    log.info(f"\n{'='*70}")
    log.info("MODULE 2 MODEL COMPARISON")
    log.info(f"{'='*70}")
    log.info(comp[['model','auc','f1','f2','mcc','recall','precision',
                     'balanced_accuracy','prec_at_top50']].to_string(index=False))

    # ── Performance plot ────────────────────────────────────────────────────
    plt.rcParams.update({'font.family':'sans-serif','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle('Module 2 — Fraud Detection Performance', fontsize=15, fontweight='bold')

    y_val = y_all[val_mask]
    scores_d = {
        'Isolation Forest': iso_scores[val_mask],
        'XGBoost':          xgb_scores[val_mask],
        'PU Learning':      pu_scores[val_mask],
        'Ensemble':         ens_scores[val_mask],
    }
    cols = {'Isolation Forest':'#9CA3AF','XGBoost':'#3B82F6',
            'PU Learning':'#16A34A','Ensemble':'#F59E0B'}

    # ROC
    ax = axes[0,0]
    ax.plot([0,1],[0,1],'k--',linewidth=1.2, alpha=0.5, label='Random')
    for n, s in scores_d.items():
        fpr, tpr, _ = roc_curve(y_val, s)
        auc = roc_auc_score(y_val, s)
        ax.plot(fpr, tpr, color=cols[n], linewidth=2.2, label=f'{n} (AUC={auc:.3f})')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', fontweight='bold'); ax.legend(fontsize=9, loc='lower right')

    # PR
    ax = axes[0,1]
    ax.axhline(y_val.mean(), color='gray', linestyle='--', linewidth=1.2,
               label=f'Baseline ({y_val.mean():.2f})')
    for n, s in scores_d.items():
        prec, rec, _ = precision_recall_curve(y_val, s)
        ap = average_precision_score(y_val, s)
        ax.plot(rec, prec, color=cols[n], linewidth=2.2, label=f'{n} (AP={ap:.3f})')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve', fontweight='bold'); ax.legend(fontsize=9, loc='upper right')

    # Metric bars: F1 / F2
    ax = axes[1,0]
    models = comp['model'].tolist()
    bar_colors = [cols[m] for m in models]
    x = np.arange(len(models)); w = 0.27
    for i, (col, lbl) in enumerate(zip(['f1','f2','mcc'],['F1','F2','MCC'])):
        ax.bar(x + (i-1)*w, comp[col], w, label=lbl, alpha=0.85,
               color=['#3B82F6','#16A34A','#F59E0B'][i], zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=15, ha='right', fontsize=10)
    ax.set_title('F1 / F2 / MCC by Model', fontweight='bold')
    ax.yaxis.grid(True, alpha=0.4, zorder=0); ax.legend(fontsize=9)
    ax.set_ylim(0, 0.7)

    # Precision @ Top-50 and Recall
    ax = axes[1,1]
    for i, (col, lbl) in enumerate(zip(['prec_at_top50','recall'],['Prec@Top-50','Recall'])):
        ax.bar(x + (i-0.5)*w*2, comp[col], w*2, label=lbl, alpha=0.85,
               color=['#7C3AED','#EF4444'][i], zorder=3)
    ax.axhline(y=y_val.mean(), color='gray', linestyle='--', linewidth=1,
               label=f'P@50 baseline ({y_val.mean():.2f})')
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=15, ha='right', fontsize=10)
    ax.set_title('Precision @ Top-50 vs Recall', fontweight='bold')
    ax.yaxis.grid(True, alpha=0.4, zorder=0); ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "module2_performance.png"), dpi=150, bbox_inches='tight')
    log.info(f"\n  Saved plot: module2_performance.png")
    log.info("\nDone.")


if __name__ == "__main__":
    main()
