"""Multimodal incident-cause classifier over fused features (Plan 2.2).
Inputs come from other modules (CV anomaly score from Member 1, doc similarity from Member 3,
metric z-scores + join quality from this module). Until those exist, use make_demo_fused()."""
from __future__ import annotations
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from .synth_timeline import CAUSES

CLASSES = CAUSES + ["undeterminable"]
FUSED = ["cv_anomaly_score", "z_torque", "z_fill", "z_label_jams", "z_inspection_offset",
         "z_reject_rate", "doc_similarity", "join_exact"]


def make_demo_fused(n_per_class: int = 80, seed: int = 0) -> pd.DataFrame:
    """SYNTHETIC placeholder with plausible cause->feature structure. Replace with real fused rows."""
    rng = np.random.default_rng(seed)
    sig = {"cap_misalignment": "z_torque", "torque_drift": "z_torque", "label_feed_jam": "z_label_jams",
           "fill_level_variation": "z_fill", "inspection_calibration_drift": "z_inspection_offset"}
    rows = []
    for c in CLASSES:
        for _ in range(n_per_class):
            r = {f: rng.normal(0, 1) for f in FUSED if f.startswith("z_")}
            r["cv_anomaly_score"] = rng.beta(2, 5) + (0.3 if c in ("cap_misalignment", "label_feed_jam") else 0)
            r["doc_similarity"] = rng.beta(2, 3) + (0.2 if c != "undeterminable" else 0)
            r["join_exact"] = int(rng.random() < (0.3 if c == "undeterminable" else 0.8))
            if c in sig: r[sig[c]] += rng.normal(4, 1)
            r["z_reject_rate"] += 3 if c != "undeterminable" else 0.5
            r["cause"] = c; rows.append(r)
    return pd.DataFrame(rows)


def train_incident_classifier(df: pd.DataFrame, seed: int = 0):
    X, y = df[FUSED], df["cause"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, class_weight="balanced",
                       random_state=seed, verbose=-1).fit(X_tr, y_tr)
    pred = m.predict(X_te)
    return m, dict(macro_f1=f1_score(y_te, pred, average="macro"),
                   report=classification_report(y_te, pred, zero_division=0))
