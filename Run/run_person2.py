# -*- coding: utf-8 -*-
"""
Execution Runner for Person 2: Text Preprocessing & Corpus Normalization Lead
Task 3 (Dataset 3: NHTSA Vehicle Complaints):
  - Step 1: Ingest NHTSA text complaints corpus
  - Step 2: Convert text to lowercase
  - Step 3: Remove punctuation & extra whitespace
  - Step 4: Tokenize text using word_tokenize
  - Step 5: Filter common English stop words
  - Step 6: Lemmatize tokens with WordNetLemmatizer
  - Hand-off: Save clean tokens to data/processed/nhtsa_tokens.pkl for Person 3

Usage:
    python run_person2.py
"""

import sys
import pathlib
import importlib.util

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Dynamically import Person 2's module from 'src/Text Preprocessing/text_preprocessing.py'
person2_file = PROJECT_ROOT / "src" / "Text Preprocessing" / "text_preprocessing.py"
spec = importlib.util.spec_from_file_location("text_preprocessing", str(person2_file))
person2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(person2)


def run():
    print("=" * 65)
    print("RUNNING PERSON 2: TEXT PREPROCESSING & CORPUS NORMALIZATION")
    print("=" * 65)

    complaints_file = PROJECT_ROOT / "data" / "raw" / "nhtsa" / "complaints.csv"
    if not complaints_file.exists():
        complaints_file = PROJECT_ROOT / "datasets" / "nhtsa" / "complaints.csv"

    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Step 1: Load corpus
    print(f"\n[Step 1] Ingesting NHTSA complaint narratives from {complaints_file.name}...")
    df = person2.load_corpus(str(complaints_file), text_col="text")

    # 2. Steps 2-6: Run preprocessing pipeline
    print("\nRunning Normalization Pipeline (Steps 2-6)...")
    df_clean = person2.run_pipeline(df)

    # 3. Export clean hand-off files
    pkl_path = out_dir / "nhtsa_tokens.pkl"
    csv_path = out_dir / "nhtsa_tokens.csv"
    
    df_clean.to_pickle(pkl_path)
    df_clean[["text", "text_clean", "tokens_lemma"]].to_csv(csv_path, index=False)

    empty_tokens_count = int((df_clean["tokens_lemma"].str.len() == 0).sum())
    print("\n" + "=" * 65)
    print(f"[SUCCESS] Person 2 pipeline executed successfully!")
    print(f"  Processed rows           : {len(df_clean):,}")
    print(f"  Rows with 0 tokens       : {empty_tokens_count}")
    print(f"  Hand-off Pickle file     : {pkl_path.relative_to(PROJECT_ROOT)}")
    print(f"  Human-readable CSV file  : {csv_path.relative_to(PROJECT_ROOT)}")
    print("=" * 65)


if __name__ == "__main__":
    run()
