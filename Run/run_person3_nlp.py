# -*- coding: utf-8 -*-
"""
Run/run_person3_nlp.py
======================
FactoryMind v2 — Industrial Maintenance Ticket Classification
Person 3: Evaluation, Comparison & Inference Lead

Orchestrates all three Person 3 tasks in sequence:
  Task 8  — Standardized 5-Model Unified Evaluation & Confusion Matrices
  Task 9  — Master Comparison Table, Grouped Bar Chart & Root-Cause Error Analysis (C0–C5)
  Task 10 — Unseen Industrial Maintenance Text Inference Pipeline

Usage:
    python Run/run_person3_nlp.py
"""

import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.evaluate import run_person3_full_pipeline


def run():
    t0 = time.perf_counter()
    run_person3_full_pipeline()
    elapsed = time.perf_counter() - t0
    print(f"\n[Run/run_person3_nlp] Total Execution Time: {elapsed:.2f}s")


if __name__ == "__main__":
    run()
