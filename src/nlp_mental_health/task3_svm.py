# -*- coding: utf-8 -*-
"""
task3_svm.py
============
FactoryMind v2 — NLP Mental Health Classification
Person 1: Data & Classical ML Lead — Task 3

Baseline Model: LinearSVC
  - Loads X_train_tfidf (sparse) + y_train from processed data
  - Instantiates LinearSVC(C=1.0, class_weight='balanced', random_state=3)
  - Times training with time.perf_counter()
  - Saves:
      models/mental_health/svm_model.pkl
      data/processed/mental_health/svm_test_preds.npy

Usage:
    python src/nlp_mental_health/task3_svm.py
"""

import pathlib
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder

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

SVM_PKL           = MODEL_DIR / "svm_model.pkl"
SVM_PREDS         = DATA_DIR  / "svm_test_preds.npy"
SVM_LABEL_ENC     = MODEL_DIR / "svm_label_encoder.pkl"


def _check_prerequisites():
    for p in (TRAIN_CSV, TEST_CSV, X_TRAIN_TFIDF_NPZ, X_TEST_TFIDF_NPZ):
        if not p.exists():
            sys.exit(f"[ERROR] Required file missing: {p}\n"
                     "        Run task1_prepare.py and task2_features.py first.")


def main() -> dict:
    print("=" * 65)
    print("TASK 3 — Baseline Model: LinearSVC (SVM)")
    print("=" * 65)

    _check_prerequisites()

    # --- Load labels ---
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["status"])
    y_test  = le.transform(test_df["status"])

    with open(SVM_LABEL_ENC, "wb") as fh:
        pickle.dump(le, fh)

    print(f"  Classes  : {list(le.classes_)}")
    print(f"  y_train  : {len(y_train):,} samples")
    print(f"  y_test   : {len(y_test):,}  samples")

    # --- Load TF-IDF features ---
    X_train = scipy.sparse.load_npz(str(X_TRAIN_TFIDF_NPZ))
    X_test  = scipy.sparse.load_npz(str(X_TEST_TFIDF_NPZ))
    print(f"  X_train_tfidf : {X_train.shape}")
    print(f"  X_test_tfidf  : {X_test.shape}")

    # --- Instantiate & train ---
    print("\n  Instantiating LinearSVC(C=1.0, class_weight='balanced', random_state=3) …")
    clf = LinearSVC(C=1.0, class_weight="balanced", random_state=3, max_iter=2000)

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    fit_duration = time.perf_counter() - t0

    print(f"  Fit duration : {fit_duration:.4f} s")

    # --- Predict on test set ---
    y_pred = clf.predict(X_test)

    # Quick accuracy report
    accuracy = (y_pred == y_test).mean()
    print(f"  Test accuracy : {accuracy:.4f}")

    # --- Save artefacts ---
    with open(SVM_PKL, "wb") as fh:
        pickle.dump(clf, fh)
    np.save(str(SVM_PREDS), y_pred)

    print(f"\n  Saved → {SVM_PKL}")
    print(f"  Saved → {SVM_PREDS}")
    print(f"\n[Task 3] COMPLETE ✓  (fit_duration={fit_duration:.4f}s, acc={accuracy:.4f})")

    return {
        "model":        clf,
        "label_encoder": le,
        "y_pred":       y_pred,
        "y_test":       y_test,
        "fit_duration": fit_duration,
        "accuracy":     accuracy,
    }


if __name__ == "__main__":
    main()
