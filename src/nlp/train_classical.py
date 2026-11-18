# -*- coding: utf-8 -*-
"""
src/nlp/train_classical.py
==========================
Task 3 & 4: Classical Machine Learning Baselines for FactoryMind v2.
  - Task 3: Support Vector Machine (linear SVC(class_weight="balanced", random_state=3))
  - Task 4: Multinomial Naive Bayes (MultinomialNB())
Trained on TF-IDF features and evaluated on test.csv across 6 defect categories
(C0 to C5) with identical metrics and class order.
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from src.nlp.arabic import extract_ngrams

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"

CLASS_LABELS = [0, 1, 2, 3, 4, 5]
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4", "C5"]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> Dict[str, Any]:
    """
    Computes unified evaluation metrics:
      Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1,
      and Confusion Matrix.
    """
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    results = {
        "model": model_name,
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "class_order": CLASS_NAMES,
        "classification_report": report,
    }
    return results


def train_svm(
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
    y_test: np.ndarray,
    artifacts_dir: Path = ARTIFACTS_DIR,
    models_dir: Path = MODELS_DIR,
    random_state: int = 3,
) -> Tuple[SVC, Dict[str, Any], np.ndarray]:
    """
    Task 3: Train linear SVC(class_weight="balanced", random_state=3) on TF-IDF features.
    Saves:
      - artifacts/svm_results.json
      - artifacts/svm_test_preds.npy
      - models/svm_model.pkl
    """
    print("\n" + "=" * 65)
    print("  [Task 3] Training Support Vector Machine Baseline (Linear SVC)")
    print("=" * 65)

    svm = SVC(kernel="linear", class_weight="balanced", random_state=random_state)
    svm.fit(X_train, y_train)

    y_pred_svm = svm.predict(X_test)
    metrics = compute_metrics(y_test, y_pred_svm, "Linear SVC")

    print(f"  SVM Test Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  SVM Macro-F1:         {metrics['macro_f1']:.4f}")
    print(f"  SVM Weighted-F1:      {metrics['weighted_f1']:.4f}")

    # Save artifacts
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    results_path = artifacts_dir / "svm_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    np.save(artifacts_dir / "svm_test_preds.npy", y_pred_svm)
    
    model_path = models_dir / "svm_model.pkl"
    joblib.dump(svm, model_path)

    print(f"  Saved SVM results to: {results_path}")
    print(f"  Saved SVM model to:   {model_path}")

    return svm, metrics, y_pred_svm


def train_nb(
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
    y_test: np.ndarray,
    artifacts_dir: Path = ARTIFACTS_DIR,
    models_dir: Path = MODELS_DIR,
) -> Tuple[MultinomialNB, Dict[str, Any], np.ndarray]:
    """
    Task 4: Train MultinomialNB on TF-IDF features.
    Saves:
      - artifacts/nb_results.json
      - artifacts/nb_test_preds.npy
      - models/nb_model.pkl
    """
    print("\n" + "=" * 65)
    print("  [Task 4] Training Naive Bayes Baseline (MultinomialNB)")
    print("=" * 65)

    nb = MultinomialNB()
    nb.fit(X_train, y_train)

    y_pred_nb = nb.predict(X_test)
    metrics = compute_metrics(y_test, y_pred_nb, "Multinomial Naive Bayes")

    print(f"  NB Test Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  NB Macro-F1:          {metrics['macro_f1']:.4f}")
    print(f"  NB Weighted-F1:       {metrics['weighted_f1']:.4f}")

    # Save artifacts
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    results_path = artifacts_dir / "nb_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    np.save(artifacts_dir / "nb_test_preds.npy", y_pred_nb)

    model_path = models_dir / "nb_model.pkl"
    joblib.dump(nb, model_path)

    print(f"  Saved NB results to:  {results_path}")
    print(f"  Saved NB model to:    {model_path}")

    return nb, metrics, y_pred_nb


def main():
    train_csv = ARTIFACTS_DIR / "train.csv"
    test_csv = ARTIFACTS_DIR / "test.csv"
    tfidf_path = ARTIFACTS_DIR / "tfidf_vectorizer.pkl"

    if not train_csv.exists() or not test_csv.exists():
        from src.nlp.clean import prepare_dataset
        prepare_dataset()

    if not tfidf_path.exists():
        from src.nlp.preprocess import main as run_preprocess
        run_preprocess()

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    col = "statement_clean" if "statement_clean" in train_df.columns else "statement"
    train_texts = train_df[col].astype(str)
    test_texts = test_df[col].astype(str)

    y_train = train_df["label"].values.astype(int)
    y_test = test_df["label"].values.astype(int)

    vectorizer = joblib.load(tfidf_path)
    X_train_tfidf = vectorizer.transform(train_texts)
    X_test_tfidf = vectorizer.transform(test_texts)

    # Train SVM (Task 3)
    train_svm(X_train_tfidf, y_train, X_test_tfidf, y_test)

    # Train Naive Bayes (Task 4)
    train_nb(X_train_tfidf, y_train, X_test_tfidf, y_test)


if __name__ == "__main__":
    main()
