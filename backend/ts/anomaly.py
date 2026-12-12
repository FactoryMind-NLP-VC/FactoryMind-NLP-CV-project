"""Unsupervised window anomaly detection + operating-regime discovery (Plan 2.2)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, davies_bouldin_score, f1_score,
                             roc_auc_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def window_features(df: pd.DataFrame, signals: list[str], window: int = 8) -> pd.DataFrame:
    """Trailing-window mean/std/min/max per signal (causal: uses only past+current rows)."""
    r = df[signals].rolling(window, min_periods=window)
    out = pd.concat([r.mean().add_suffix("_mean"), r.std().add_suffix("_std"),
                     r.min().add_suffix("_min"), r.max().add_suffix("_max")], axis=1)
    return out


def run_window_detectors(df: pd.DataFrame, signals: list[str], baseline_n: int,
                         window: int = 8, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every detector on the incident-free baseline only; score all windows.
    Returns (scores, valid_mask-aligned feature frame). Higher score = more anomalous."""
    F = window_features(df, signals, window)
    valid = F.notna().all(axis=1).to_numpy()
    base = F.iloc[:baseline_n][valid[:baseline_n]]
    sc = StandardScaler().fit(base)
    Z = pd.DataFrame(sc.transform(F.fillna(F.mean())), index=F.index, columns=F.columns)
    Zb = Z.loc[base.index]
    scores = pd.DataFrame(index=df.index)
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(Zb)
    scores["isolation_forest"] = -iso.score_samples(Z)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Zb)
    scores["lof"] = -lof.score_samples(Z)
    svm = OneClassSVM(nu=0.05, gamma="scale").fit(Zb)
    scores["oneclass_svm"] = -svm.decision_function(Z)
    mean_cols = [c for c in Z.columns if c.endswith("_mean")]
    scores["rolling_z"] = Z[mean_cols].abs().max(axis=1)      # max |z| of window means vs baseline
    scores[~valid] = np.nan
    return scores, F


def evaluate_detectors(scores: pd.DataFrame, labels: np.ndarray, baseline_n: int,
                       quantile: float = 0.995) -> pd.DataFrame:
    """AUROC / PR-AUC on post-baseline windows; F1 at a threshold set on the baseline only."""
    rows = []
    post = np.arange(len(scores)) >= baseline_n
    for name in scores.columns:
        s = scores[name]; ok = post & s.notna().to_numpy()
        thr = np.nanquantile(s.iloc[:baseline_n], quantile)
        rows.append(dict(detector=name, roc_auc=roc_auc_score(labels[ok], s[ok]),
                         pr_auc=average_precision_score(labels[ok], s[ok]),
                         f1=f1_score(labels[ok], (s[ok] > thr).astype(int)), threshold=thr))
    return pd.DataFrame(rows).set_index("detector")


def cluster_regimes(df: pd.DataFrame, features: list[str], k_range=range(2, 9), seed: int = 0):
    """KMeans + GaussianMixture over k; Silhouette (higher better) and Davies-Bouldin (lower better).
    Returns (metrics_df, best_k, pca_df with 2D projection and labels for the best KMeans)."""
    Z = StandardScaler().fit_transform(df[features])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        gm = GaussianMixture(n_components=k, random_state=seed).fit(Z)
        gl = gm.predict(Z)
        rows.append(dict(k=k,
                         km_silhouette=silhouette_score(Z, km.labels_), km_davies_bouldin=davies_bouldin_score(Z, km.labels_),
                         gmm_silhouette=silhouette_score(Z, gl), gmm_davies_bouldin=davies_bouldin_score(Z, gl),
                         gmm_bic=gm.bic(Z)))
    m = pd.DataFrame(rows).set_index("k")
    best_k = int(m["km_silhouette"].idxmax())
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit_predict(Z)
    xy = PCA(n_components=2, random_state=seed).fit_transform(Z)
    return m, best_k, pd.DataFrame({"pc1": xy[:, 0], "pc2": xy[:, 1], "regime": labels}, index=df.index)
