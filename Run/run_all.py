# -*- coding: utf-8 -*-
"""
Master Execution Pipeline: FactoryMind Project
Executes the complete pipeline in order:
  1. Person 1: Environment, Ingestion & Data Hygiene Lead (Tasks 1 & 2)
  2. Person 2: Text Preprocessing & Corpus Normalization Lead (Task 3)
  3. Person 3: AI Model Sequence & Target Engineering Lead (Task 4)

Usage:
    python run_all.py
"""

import sys
import pathlib
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import run_person1
import run_person2
import run_person3


def main():
    start_time = time.time()
    print("\n" + "#" * 70)
    print("       FACTORYMIND END-TO-END PIPELINE ORCHESTRATION")
    print("#" * 70)

    # Stage 1: Person 1
    print("\n>>> STAGE 1: PERSON 1 (INGESTION & CLEANING) <<<")
    run_person1.run()

    # Stage 2: Person 2
    print("\n>>> STAGE 2: PERSON 2 (TEXT PREPROCESSING & LEMMATIZATION) <<<")
    run_person2.run()

    # Stage 3: Person 3
    print("\n>>> STAGE 3: PERSON 3 (SEQUENCE ENGINE & TARGET ENCODING) <<<")
    run_person3.run()

    elapsed = time.time() - start_time
    print("\n" + "#" * 70)
    print(f"[SUCCESS] FACTORYMIND PROJECT COMPLETED SUCCESSFULLY IN {elapsed:.2f}s!")
    print("All datasets processed, tokenized, padded, and prepared for modeling.")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
