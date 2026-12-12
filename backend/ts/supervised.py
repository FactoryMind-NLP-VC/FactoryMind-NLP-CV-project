"""Supervised failure classification on AI4I (Plan 2.2).
AI4I labels follow synthetic rules: results validate the METHOD, not live plant forecasting."""
from __future__ import annotations
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import FEATURES, MODES, split_xy


def make_models(seed: int, pos_weight: float, weighted: bool = True) -> dict:
    cw = "balanced" if weighted else None
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(class_weight=cw, max_iter=2000)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed,
            class_weight="balanced_subsample" if weighted else None),
        "lightgbm": LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, scale_pos_weight=pos_weight if weighted else 1.0,
            random_state=seed, verbose=-1),
    }


def pick_threshold(y_val, p_val) -> float:
    """F1-optimal threshold chosen on VALIDATION data only."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))]) if len(thr) else 0.5


def score(y_true, proba, thr) -> dict:
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(roc_auc=roc_auc_score(y_true, proba), pr_auc=average_precision_score(y_true, proba),
                precision=prec, recall=rec, f1=(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
                threshold=thr, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def train_machine_failure(df: pd.DataFrame, seed: int = 42, smote: bool = False):
    """Train LR / RF / LightGBM on binary machine failure. Class weights by default;
    smote=True applies SMOTE to the TRAINING split only (and disables weights)."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_xy(df, "machine_failure", seed)
    if smote:
        X_fit, y_fit = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
    else:
        X_fit, y_fit = X_tr, y_tr
    pos_w = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    models, rows = make_models(seed, pos_w, weighted=not smote), []
    for name, m in models.items():
        m.fit(X_fit, y_fit)
        thr = pick_threshold(y_va, m.predict_proba(X_va)[:, 1])
        rows.append(dict(model=name, **score(y_te, m.predict_proba(X_te)[:, 1], thr)))
    return models, pd.DataFrame(rows).set_index("model"), (X_te, y_te)


def train_failure_modes(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """One-vs-Rest LightGBM, one binary model per failure mode (multi-label).
    RNF is random by construction in AI4I: expect near-chance performance."""
    rows = []
    for mode in MODES:
        if df[mode].sum() < 10:
            rows.append(dict(mode=mode, note="too few positives")); continue
        X_tr, X_va, X_te, y_tr, y_va, y_te = split_xy(df, mode, seed)
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1,
                           scale_pos_weight=(y_tr == 0).sum() / max((y_tr == 1).sum(), 1),
                           random_state=seed)
        m.fit(X_tr, y_tr)
        thr = pick_threshold(y_va, m.predict_proba(X_va)[:, 1])
        rows.append(dict(mode=mode, n_pos=int(df[mode].sum()), **score(y_te, m.predict_proba(X_te)[:, 1], thr)))
    return pd.DataFrame(rows).set_index("mode")


def shap_summary(model, X, path: str, max_rows: int = 2000) -> str:
    """Save a SHAP beeswarm for a tree model; fall back to feature importances."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Xs = X.sample(min(len(X), max_rows), random_state=0)
    try:
        import shap
        sv = shap.TreeExplainer(model).shap_values(Xs)
        sv = sv[1] if isinstance(sv, list) else sv
        shap.summary_plot(sv, Xs, show=False)
    except Exception:
        plt.figure(); imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
        imp.plot.barh(title="Feature importance (SHAP unavailable)")
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close("all")
    return path
