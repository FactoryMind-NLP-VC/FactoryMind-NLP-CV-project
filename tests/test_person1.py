# -*- coding: utf-8 -*-
"""
Tests for Person 1: Environment, Ingestion & Data Hygiene Lead
Tests Tasks 1 & 2:
  - Step 1 & 3: AI4I and SECOM Ingestion and DataFrame Loading
  - Step 4: Data Clean - Null Values checking & Median Imputation
  - Step 5: Data Clean - Duplicate Row detection and removal

Run with:
    python tests/test_person1.py
"""

import sys
import pathlib
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.ai4i_ingest import load_ai4i, summarize as summarize_ai4i
from src.ingestion.secom_ingest import load_secom, summarize as summarize_secom
from src.cleaning.clean_secom import median_impute, HIGH_MISS


def test_ai4i_ingestion():
    """Test AI4I 2020 Predictive Maintenance loading and schema."""
    ai4i_path = PROJECT_ROOT / "data" / "raw" / "ai4i_2020" / "predictive_maintenance.csv"
    if not ai4i_path.exists():
        ai4i_path = PROJECT_ROOT / "datasets" / "ai4i_2020" / "predictive_maintenance.csv"
    
    assert ai4i_path.exists(), f"AI4I dataset not found at {ai4i_path}"
    df = load_ai4i(str(ai4i_path))
    
    assert isinstance(df, pd.DataFrame), "AI4I should load as a DataFrame"
    assert len(df) == 10000, f"Expected 10,000 rows, got {len(df)}"
    assert "Machine failure" in df.columns, "Machine failure target column missing"
    
    summary = summarize_ai4i(df)
    assert summary["duplicate_rows"] == 0, "AI4I should have 0 duplicate rows"
    print("[PASS] [Person 1] Test AI4I Ingestion Passed (10,000 rows, 0 duplicates)")


def test_secom_ingestion():
    """Test SECOM dataset loading and sensor features."""
    secom_path = PROJECT_ROOT / "data" / "raw" / "secom" / "uci-secom.csv"
    if not secom_path.exists():
        secom_path = PROJECT_ROOT / "datasets" / "secom" / "uci-secom.csv"
    
    assert secom_path.exists(), f"SECOM dataset not found at {secom_path}"
    df = load_secom(str(secom_path))
    
    assert isinstance(df, pd.DataFrame), "SECOM should load as a DataFrame"
    assert len(df) == 1567, f"Expected 1,567 rows, got {len(df)}"
    assert "Pass/Fail" in df.columns, "'Pass/Fail' column missing"
    assert "Time" in df.columns, "'Time' column missing"
    
    summary = summarize_secom(df)
    assert summary["rows"] == 1567
    assert summary["columns"] == 592
    print("[PASS] [Person 1] Test SECOM Ingestion Passed (1,567 rows, 592 columns)")


def test_secom_median_imputation():
    """Test median value imputation on numeric columns with missing values."""
    # Create test sample with known NaNs
    test_df = pd.DataFrame({
        "0": [10.0, np.nan, 30.0, 40.0],
        "1": [1.0, 2.0, np.nan, 4.0],
        "Pass/Fail": [-1, -1, 1, -1]
    })
    
    # Expected medians: col '0' median of [10, 30, 40] is 30.0; col '1' median of [1, 2, 4] is 2.0
    imputed_df = median_impute(test_df.copy(), ["0", "1"])
    
    assert imputed_df["0"].isnull().sum() == 0, "Column 0 should have no missing values after imputation"
    assert imputed_df["1"].isnull().sum() == 0, "Column 1 should have no missing values after imputation"
    assert imputed_df.loc[1, "0"] == 30.0, f"Expected 30.0 for imputed index 1, got {imputed_df.loc[1, '0']}"
    assert imputed_df.loc[2, "1"] == 2.0, f"Expected 2.0 for imputed index 2, got {imputed_df.loc[2, '1']}"
    print("[PASS] [Person 1] Test SECOM Median Imputation Logic Passed")


def test_duplicate_check_and_removal():
    """Test duplicate detection and removal functionality."""
    df_with_dupes = pd.DataFrame({
        "feature1": [1.0, 2.0, 2.0, 3.0],
        "feature2": ["A", "B", "B", "C"],
        "target": [0, 1, 1, 0]
    })
    
    dupes_count = int(df_with_dupes.duplicated().sum())
    assert dupes_count == 1, f"Expected 1 duplicate, got {dupes_count}"
    
    deduped = df_with_dupes.drop_duplicates()
    assert len(deduped) == 3, f"Expected 3 rows after drop_duplicates, got {len(deduped)}"
    print("[PASS] [Person 1] Test Duplicate Check & Removal Passed")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("RUNNING PERSON 1 TESTS (Ingestion & Data Hygiene)")
    print("=" * 50)
    test_ai4i_ingestion()
    test_secom_ingestion()
    test_secom_median_imputation()
    test_duplicate_check_and_removal()
    print("\n[SUCCESS] ALL PERSON 1 TESTS PASSED SUCCESSFULLY!")
    print("=" * 50)
