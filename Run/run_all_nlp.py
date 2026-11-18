# -*- coding: utf-8 -*-
"""
Run/run_all_nlp.py
==================
FactoryMind v2 — End-to-End NLP Pipeline Orchestration
Executes Person 1, Person 2, and Person 3 in strict order:
  - Person 1: Data Cleaning, 80/20 Stratified Split, TF-IDF, Keras Tokenizer, SVM & NB Baselines
  - Person 2: Simple RNN, Bi-LSTM, and Bi-GRU Training + 3-Panel Learning Curves
  - Person 3: Unified 5-Model Evaluation, Master Comparison, Root-Cause Analysis, and Unseen Text Inference

Usage:
    python Run/run_all_nlp.py
"""

import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import run_person1_nlp
import run_person2_nlp
import run_person3_nlp


def banner(msg: str) -> None:
    print("\n" + "█" * 70)
    print(f"  {msg}")
    print("█" * 70)


def main():
    start_time = time.perf_counter()
    banner("FACTORYMIND V2: END-TO-END INDUSTRIAL NLP PIPELINE")
    print("Classifying Defect Root-Causes (C0 to C5) Across Automated Packaging Lines\n")

    # Stage 1: Person 1
    banner("STAGE 1: PERSON 1 (DATA HYGIENE, SPLIT, TF-IDF, TOKENIZATION, SVM & NB)")
    t1 = time.perf_counter()
    run_person1_nlp.run()
    print(f"  >>> Stage 1 Finished in {time.perf_counter() - t1:.2f}s")

    # Stage 2: Person 2
    banner("STAGE 2: PERSON 2 (DEEP LEARNING: SIMPLE RNN, BI-LSTM, BI-GRU & LEARNING CURVES)")
    t2 = time.perf_counter()
    run_person2_nlp.run()
    print(f"  >>> Stage 2 Finished in {time.perf_counter() - t2:.2f}s")

    # Stage 3: Person 3
    banner("STAGE 3: PERSON 3 (EVALUATION, 5-MODEL COMPARISON, ERROR ANALYSIS & UNSEEN INFERENCE)")
    t3 = time.perf_counter()
    run_person3_nlp.run()
    print(f"  >>> Stage 3 Finished in {time.perf_counter() - t3:.2f}s")

    total_elapsed = time.perf_counter() - start_time
    banner(f"ALL 3 STAGES COMPLETED SUCCESSFULLY IN {total_elapsed:.2f}s!")
    print(f"Artifacts: {PROJECT_ROOT / 'artifacts'}")
    print(f"Evaluation Outputs: {PROJECT_ROOT / 'outputs_p3'}\n")


if __name__ == "__main__":
    main()
