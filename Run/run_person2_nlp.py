# -*- coding: utf-8 -*-
"""
Run/run_person2_nlp.py
======================
FactoryMind v2 — Industrial Maintenance Ticket Classification
Person 2: Deep Learning (RNN) Lead

Orchestrates all three Person 2 tasks in sequence:
  Task 5 — Simple RNN Architecture & Training
  Task 6 — Bidirectional LSTM Architecture & Training
  Task 7 — Bidirectional GRU Architecture & Training
  Task 8 (DL Curves) — 3-Panel Learning Curves Generation

Usage:
    python Run/run_person2_nlp.py
"""

import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.deep_learning import train_all_dl_models


def run():
    t0 = time.perf_counter()
    train_all_dl_models()
    elapsed = time.perf_counter() - t0
    print(f"\n[Run/run_person2_nlp] Total Execution Time: {elapsed:.2f}s")


if __name__ == "__main__":
    run()
