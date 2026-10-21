# -*- coding: utf-8 -*-
"""
Execution Runner for Person 1: Environment, Ingestion & Data Hygiene Lead
Tasks 1 & 2:
  - Step 1 & 3: Load AI4I 2020 Predictive Maintenance & SECOM datasets
  - Step 4: Data Clean - Inspect missing records & perform median imputation on numeric columns (<30% missing)
  - Step 5: Data Clean - Check & Drop duplicated rows and export clean processed datasets

Usage:
    python run_person1.py
"""

import sys
import pathlib
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.ai4i_ingest import load_ai4i, summarize as summarize_ai4i
from src.ingestion.secom_ingest import load_secom, summarize as summarize_secom
from src.cleaning.clean_ai4i import main as clean_ai4i_main
from src.cleaning.clean_secom import main as clean_secom_main


def run():
    print("=" * 65)
    print("RUNNING PERSON 1: INGESTION & DATA HYGIENE PIPELINE")
    print("=" * 65)

    # 1. AI4I Ingestion & Cleaning
    ai4i_raw = PROJECT_ROOT / "data" / "raw" / "ai4i_2020" / "predictive_maintenance.csv"
    if not ai4i_raw.exists():
        ai4i_raw = PROJECT_ROOT / "datasets" / "ai4i_2020" / "predictive_maintenance.csv"
    
    print("\n--- [Step 1 & 3] Loading AI4I 2020 Predictive Maintenance ---")
    df_ai4i = load_ai4i(str(ai4i_raw))
    summary_ai4i = summarize_ai4i(df_ai4i)
    print(f"  Rows: {summary_ai4i['rows']:,} | Columns: {summary_ai4i['columns']}")
    print(f"  Duplicates detected: {summary_ai4i['duplicate_rows']}")
    print(f"  Total missing values: {sum(summary_ai4i['missing_counts'].values())}")

    print("\n--- [Step 5] Processing AI4I Dataset to data/processed/ai4i/ ---")
    clean_ai4i_main(write=True, overwrite=True)

    # 2. SECOM Ingestion & Cleaning
    secom_raw = PROJECT_ROOT / "data" / "raw" / "secom" / "uci-secom.csv"
    if not secom_raw.exists():
        secom_raw = PROJECT_ROOT / "datasets" / "secom" / "uci-secom.csv"

    print("\n--- [Step 1 & 3] Loading UCI SECOM Dataset ---")
    df_secom = load_secom(str(secom_raw))
    summary_secom = summarize_secom(df_secom)
    print(f"  Rows: {summary_secom['rows']:,} | Columns: {summary_secom['columns']}")
    print(f"  Duplicates detected: {summary_secom['duplicate_rows']}")
    
    print("\n--- [Step 4 & 5] Performing Median Imputation (<30% missing) & Saving ---")
    clean_secom_main(write=True, overwrite=True)

    print("\n" + "=" * 65)
    print("[SUCCESS] Person 1 pipeline executed cleanly!")
    print("Processed outputs:")
    print(f"  - data/processed/ai4i/predictive_maintenance.csv")
    print(f"  - data/processed/secom/uci-secom_cleaned.csv")
    print("=" * 65)


if __name__ == "__main__":
    run()
