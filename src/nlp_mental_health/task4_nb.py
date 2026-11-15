# -*- coding: utf-8 -*-
"""
task4_nb.py
===========
FactoryMind v2 — NLP Mental Health Classification
Person 1: Data & Classical ML Lead — Task 4

Baseline Model: MultinomialNB
  - Loads X_train_tfidf (sparse) + y_train from processed data
  - Instantiates MultinomialNB(alpha=0.5)
  - Times training with time.perf_counter()
  - Saves:
      models/mental_health/nb_model.pkl
      data/processed/mental_health/nb_test_preds.npy

NOTE: TF-IDF with sublinear_tf=True can produce values ≥ 0, which is fine
for MultinomialNB.  We use a MinMaxScaler shift (clamp negatives to 0) only
if any negative values are detected, keeping the pipeline robust.

Usage:
    python src/nlp_mental_health/task4_nb.py
"""

import pathlib
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR     = PROJECT_ROOT / "data" / "processed" / "mental_health"
MODEL_DIR    = PROJECT_ROOT / "models" / "mental_health"

TRAIN_CSV         = DATA_DIR / "train.csv"
TEST_CSV          = DATA_DIR / "test.csv"
X_TRAIN_TFIDF_NPZ = DATA_DIR / "X_train_tfidf.npz"
X_TEST_TFIDF_NPZ  = DATA_DIR / "X_test_tfidf.npz"
SVM_LABEL_ENC     = MODEL_DIR / "svm_label_encoder.pkl"   # reuse from Task 3

NB_PKL            = MODEL_DIR / "nb_model.pkl"
NB_PREDS          = DATA_DIR  / "nb_test_preds.npy"


def _check_prerequisites():
    for p in (TRAIN_CSV, TEST_CSV, X_TRAIN_TFIDF_NPZ, X_TEST_TFIDF_NPZ):
        if not p.exists():
            sys.exit(f"[ERROR] Required file missing: {p}\n"
                     "        Run task1_prepare.py and task2_features.py first.")


def _ensure_non_negative(mat: scipy.sparse.spmatrix) -> scipy.sparse.spmatrix:
    """
    MultinomialNB requires non-negative features.
    TF-IDF with sublinear_tf produces log(tf)+1 ≥ 0 for tf≥1, but guard anyway.
    """
    if mat.min() < 0:
        print("  [WARN] Negative TF-IDF values detected — clamping to 0 for MultinomialNB.")
        mat = mat.maximum(0)
    return mat


def main() -> dict:
    print("=" * 65)
    print("TASK 4 — Baseline Model: MultinomialNB (Naive Bayes)")
    print("=" * 65)

    _check_prerequisites()

    # --- Load labels (reuse LabelEncoder from Task 3 if available) ---
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    if SVM_LABEL_ENC.exists():
        with open(SVM_LABEL_ENC, "rb") as fh:
            le = pickle.load(fh)
        print("  LabelEncoder loaded from Task 3 artefact.")
    else:
        le = LabelEncoder()
        le.fit(train_df["status"])

    y_train = le.transform(train_df["status"])
    y_test  = le.transform(test_df["status"])

    print(f"  Classes  : {list(le.classes_)}")
    print(f"  y_train  : {len(y_train):,} samples")
    print(f"  y_test   : {len(y_test):,}  samples")

    # --- Load TF-IDF features ---
    X_train = scipy.sparse.load_npz(str(X_TRAIN_TFIDF_NPZ))
    X_test  = scipy.sparse.load_npz(str(X_TEST_TFIDF_NPZ))

    X_train = _ensure_non_negative(X_train)
    X_test  = _ensure_non_negative(X_test)

    print(f"  X_train_tfidf : {X_train.shape}")
    print(f"  X_test_tfidf  : {X_test.shape}")

    # --- Instantiate & train ---
    print("\n  Instantiating MultinomialNB(alpha=0.5) …")
    nb = MultinomialNB(alpha=0.5)

    t0 = time.perf_counter()
    nb.fit(X_train, y_train)
    fit_duration = time.perf_counter() - t0

    print(f"  Fit duration : {fit_duration:.4f} s")

    # --- Predict on test set ---
    y_pred = nb.predict(X_test)

    accuracy = (y_pred == y_test).mean()
    print(f"  Test accuracy : {accuracy:.4f}")

    # --- Save artefacts ---
    with open(NB_PKL, "wb") as fh:
        pickle.dump(nb, fh)
    np.save(str(NB_PREDS), y_pred)

    print(f"\n  Saved → {NB_PKL}")
    print(f"  Saved → {NB_PREDS}")
    print(f"\n[Task 4] COMPLETE ✓  (fit_duration={fit_duration:.4f}s, acc={accuracy:.4f})")

    return {
        "model":        nb,
        "label_encoder": le,
        "y_pred":       y_pred,
        "y_test":       y_test,
        "fit_duration": fit_duration,
        "accuracy":     accuracy,
    }


if __name__ == "__main__":
    main()
