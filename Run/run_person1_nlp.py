# -*- coding: utf-8 -*-
"""
Run/run_person1_nlp.py
======================
FactoryMind v2 — Industrial Maintenance Ticket Classification
Person 1: Data & Classical ML Lead

Orchestrates all four Person 1 tasks in sequence:
  Task 1 — Shared Dataset Preparation & Cleaning (src.nlp.clean)
  Task 2 — Text Feature Preparation (TF-IDF & Keras Tokenizer) (src.nlp.preprocess)
  Task 3 — Support Vector Machine Baseline (Linear SVC) (src.nlp.train_classical)
  Task 4 — Naive Bayes Baseline (MultinomialNB) (src.nlp.train_classical)

Usage:
    python Run/run_person1_nlp.py
"""

import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.clean import prepare_dataset
from src.nlp.preprocess import main as run_preprocessing
from src.nlp.train_classical import main as run_classical_training


def banner(title: str) -> None:
    print("\n" + "═" * 65)
    print(f"  {title}")
    print("═" * 65)


def run():
    t_global_start = time.perf_counter()

    banner("PERSON 1 NLP PIPELINE — FactoryMind v2")
    print("Root-cause Defect Categories: C0 to C5 (Industrial Packaging Lines)")

    # ── Task 1: Prepare Shared Dataset ──────────────────────────────────────
    banner("TASK 1: Dataset Generation, Cleaning & 80/20 Stratified Split")
    t0 = time.perf_counter()
    prepare_dataset(random_state=3, test_size=0.20)
    print(f"  [Task 1 Elapsed: {time.perf_counter() - t0:.2f}s]")

    # ── Task 2: Text Feature Preparation ────────────────────────────────────
    banner("TASK 2: TF-IDF Vectorization & Keras Sequence Tokenization")
    t0 = time.perf_counter()
    run_preprocessing()
    print(f"  [Task 2 Elapsed: {time.perf_counter() - t0:.2f}s]")

    # ── Tasks 3 & 4: SVM & Naive Bayes Classical Baselines ─────────────────
    banner("TASKS 3 & 4: Linear SVC & MultinomialNB Baselines Training & Eval")
    t0 = time.perf_counter()
    run_classical_training()
    print(f"  [Tasks 3 & 4 Elapsed: {time.perf_counter() - t0:.2f}s]")

    total_time = time.perf_counter() - t_global_start
    banner(f"PERSON 1 NLP PIPELINE COMPLETED SUCCESSFULLY [{total_time:.2f}s]")


if __name__ == "__main__":
    run()
