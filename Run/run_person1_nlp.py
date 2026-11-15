# -*- coding: utf-8 -*-
"""
Run/run_person1_nlp.py
======================
FactoryMind v2 — NLP Mental Health Classification
Person 1: Data & Classical ML Lead

Orchestrates all four tasks in sequence:
  Task 1 — Dataset Preparation & Cleaning
  Task 2 — Feature Engineering (TF-IDF + Seq)
  Task 3 — Baseline SVM (LinearSVC)
  Task 4 — Baseline Naive Bayes (MultinomialNB)

Usage:
    python Run/run_person1_nlp.py
"""

import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp_mental_health.generate_raw_dataset import main as generate_raw
from src.nlp_mental_health.task1_prepare        import main as task1
from src.nlp_mental_health.task2_features       import main as task2
from src.nlp_mental_health.task3_svm            import main as task3
from src.nlp_mental_health.task4_nb             import main as task4


def banner(title: str) -> None:
    print("\n" + "═" * 65)
    print(f"  {title}")
    print("═" * 65)


def run():
    t_global_start = time.perf_counter()

    banner("PERSON 1 NLP PIPELINE — FactoryMind v2")

    # ── 0. Generate raw dataset if not already present ──────────────────────
    raw_path = PROJECT_ROOT / "data" / "raw" / "mental_health_corpus.csv"
    if not raw_path.exists():
        banner("PRE-STEP — Generating synthetic raw dataset")
        generate_raw()
    else:
        print(f"\n[PRE-STEP] Raw dataset already exists at:\n  {raw_path}")

    # ── Task 1 ───────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    task1()
    print(f"  ⏱  Task 1 wall-time: {time.perf_counter()-t0:.2f}s")

    # ── Task 2 ───────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    task2()
    print(f"  ⏱  Task 2 wall-time: {time.perf_counter()-t0:.2f}s")

    # ── Task 3 ───────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    r3 = task3()
    print(f"  ⏱  Task 3 wall-time: {time.perf_counter()-t0:.2f}s")

    # ── Task 4 ───────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    r4 = task4()
    print(f"  ⏱  Task 4 wall-time: {time.perf_counter()-t0:.2f}s")

    # ── Summary ──────────────────────────────────────────────────────────────
    total = time.perf_counter() - t_global_start
    banner("PIPELINE SUMMARY")
    print(f"  SVM  — fit_duration: {r3['fit_duration']:.4f}s | test_accuracy: {r3['accuracy']:.4f}")
    print(f"  NB   — fit_duration: {r4['fit_duration']:.4f}s | test_accuracy: {r4['accuracy']:.4f}")
    print(f"\n  Total pipeline time : {total:.2f}s")

    out_root = PROJECT_ROOT / "data" / "processed" / "mental_health"
    mdl_root = PROJECT_ROOT / "models" / "mental_health"
    print("""
  Artefacts written
  ─────────────────
  Task 1:
    data/processed/mental_health/train.csv
    data/processed/mental_health/test.csv
    data/processed/mental_health/label_map.json

  Task 2:
    models/mental_health/tfidf_vectorizer.pkl
    data/processed/mental_health/X_train_tfidf.npz
    data/processed/mental_health/X_test_tfidf.npz
    models/mental_health/seq_tokenizer.pkl
    data/processed/mental_health/X_train_seq.npy
    data/processed/mental_health/X_test_seq.npy

  Task 3:
    models/mental_health/svm_model.pkl
    data/processed/mental_health/svm_test_preds.npy

  Task 4:
    models/mental_health/nb_model.pkl
    data/processed/mental_health/nb_test_preds.npy
""")
    print("═" * 65)
    print("  [SUCCESS] Person 1 NLP pipeline completed cleanly ✓")
    print("═" * 65)


if __name__ == "__main__":
    run()
