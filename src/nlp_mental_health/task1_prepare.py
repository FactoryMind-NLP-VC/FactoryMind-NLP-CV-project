# -*- coding: utf-8 -*-
"""
task1_prepare.py
================
FactoryMind v2 — NLP Mental Health Classification
Person 1: Data & Classical ML Lead — Task 1

Dataset Preparation & Cleaning pipeline:
  1. Load raw CSV from data/raw/mental_health_corpus.csv
  2. Keep only ['statement', 'status'] columns
  3. Drop nulls and exact duplicates
  4. Merge 'Suicidal' → 'Depression'
  5. Clean text (lowercase, strip URLs/HTML/whitespace, remove punctuation
     except apostrophes, preserve negation words)
  6. Drop rows where cleaned text is empty
  7. Stratified 80/20 train/test split (random_state=3)
  8. Save:
       data/processed/mental_health/train.csv
       data/processed/mental_health/test.csv
       data/processed/mental_health/label_map.json

Usage:
    python src/nlp_mental_health/task1_prepare.py
"""

import json
import pathlib
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW_CSV      = PROJECT_ROOT / "data" / "raw" / "mental_health_corpus.csv"
OUT_DIR      = PROJECT_ROOT / "data" / "processed" / "mental_health"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV    = OUT_DIR / "train.csv"
TEST_CSV     = OUT_DIR / "test.csv"
LABEL_MAP    = OUT_DIR / "label_map.json"

# ---------------------------------------------------------------------------
# Negation words that MUST be preserved (never stripped by stopword lists)
# ---------------------------------------------------------------------------
NEGATION_WORDS = frozenset({"not", "no", "never", "nor", "none", "nobody",
                             "nothing", "neither", "nowhere", "without"})

# URL & HTML patterns
_RE_URL  = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_HTML = re.compile(r"<[^>]+>")
_RE_WS   = re.compile(r"\s+")
# Remove all punctuation EXCEPT apostrophes (preserves contractions like "don't")
_RE_PUNCT = re.compile(r"[^\w\s']")


def clean_text(text: str) -> str:
    """
    Apply the full text-cleaning pipeline:
      1. Lowercase
      2. Strip URLs
      3. Strip HTML tags
      4. Remove punctuation except apostrophes
      5. Collapse extra whitespace
      6. Negation words are naturally preserved (they survive steps 1–5).
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _RE_URL.sub(" ", text)
    text = _RE_HTML.sub(" ", text)
    text = _RE_PUNCT.sub(" ", text)
    text = _RE_WS.sub(" ", text).strip()
    return text


def load_and_clean(raw_path: pathlib.Path) -> pd.DataFrame:
    """Load raw CSV, apply all Task 1 cleaning steps, return cleaned DataFrame."""
    print(f"\n[Task 1] Loading raw data from: {raw_path}")
    df = pd.read_csv(raw_path)
    print(f"  Raw shape : {df.shape}")

    # --- Step 1: Keep only required columns ---
    required = {"statement", "status"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"[ERROR] Raw CSV is missing columns: {missing}")
    df = df[["statement", "status"]].copy()

    # --- Step 2: Drop nulls ---
    before = len(df)
    df.dropna(subset=["statement", "status"], inplace=True)
    print(f"  Dropped nulls    : {before - len(df):,} rows  (now {len(df):,})")

    # --- Step 3: Drop exact duplicates ---
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"  Dropped duplicates: {before - len(df):,} rows  (now {len(df):,})")

    # --- Step 4: Merge Suicidal → Depression ---
    n_suicidal = (df["status"] == "Suicidal").sum()
    df["status"] = df["status"].replace({"Suicidal": "Depression"})
    print(f"  Merged 'Suicidal' → 'Depression': {n_suicidal:,} rows relabelled")

    # --- Step 5: Clean text ---
    df["statement_clean"] = df["statement"].apply(clean_text)

    # --- Step 6: Drop rows where cleaned text is empty ---
    before = len(df)
    df = df[df["statement_clean"].apply(lambda t: len(t.strip()) > 0)].copy()
    print(f"  Dropped empty-after-clean: {before - len(df):,} rows  (now {len(df):,})")

    # Verify negation preservation (informational)
    sample = df["statement_clean"].head(500)
    neg_count = sample.apply(lambda t: any(w in t.split() for w in NEGATION_WORDS)).sum()
    print(f"  Negation word check (first 500): {neg_count} texts contain negation words ✓")

    print(f"  Final class distribution:\n{df['status'].value_counts().to_string()}")
    return df


def split_and_save(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split → save train.csv, test.csv, label_map.json."""
    print("\n[Task 1] Stratified 80/20 split (random_state=3) …")
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["status"],
        random_state=3,
    )
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)
    print(f"  Train : {len(train_df):,} rows | Test : {len(test_df):,} rows")

    # Save CSVs
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    print(f"  Saved → {TRAIN_CSV}")
    print(f"  Saved → {TEST_CSV}")

    # Save alphabetical label map  { label_str : int_index }
    labels_sorted = sorted(df["status"].unique().tolist())
    label_map = {label: idx for idx, label in enumerate(labels_sorted)}
    with open(LABEL_MAP, "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, indent=2)
    print(f"  Saved → {LABEL_MAP}  ({label_map})")

    return train_df, test_df


def main() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 65)
    print("TASK 1 — Dataset Preparation & Cleaning")
    print("=" * 65)
    df = load_and_clean(RAW_CSV)
    train_df, test_df = split_and_save(df)
    print("\n[Task 1] COMPLETE ✓")
    return train_df, test_df


if __name__ == "__main__":
    main()
