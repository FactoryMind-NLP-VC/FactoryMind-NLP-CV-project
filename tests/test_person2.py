# -*- coding: utf-8 -*-
"""
Tests for Person 2: Text Preprocessing & Corpus Normalization Lead
Tests Task 3 (Dataset 3: NHTSA Vehicle Complaints):
  - Step 1: Ingest NHTSA Text Corpus
  - Step 2: Convert Text to Lowercase
  - Step 3: Remove Punctuation & Extra Spaces
  - Step 4: Tokenize Text using word_tokenize
  - Step 5: Remove Stop Words
  - Step 6: Lemmatize Tokens with WordNetLemmatizer

Run with:
    python tests/test_person2.py
"""

import sys
import pathlib
import importlib.util
import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Dynamically import Person 2's module (since the folder has a space: "Text Preprocessing")
person2_file = PROJECT_ROOT / "src" / "Text Preprocessing" / "text_preprocessing.py"
spec = importlib.util.spec_from_file_location("text_preprocessing", str(person2_file))
person2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(person2)


def test_step1_load_corpus():
    """Test Step 1: Ingesting NHTSA complaint narratives into a clean text DataFrame."""
    complaints_path = PROJECT_ROOT / "data" / "raw" / "nhtsa" / "complaints.csv"
    if not complaints_path.exists():
        complaints_path = PROJECT_ROOT / "datasets" / "nhtsa" / "complaints.csv"
    
    assert complaints_path.exists(), f"Complaints dataset not found at {complaints_path}"
    df = person2.load_corpus(str(complaints_path), text_col="text")
    
    assert "text" in df.columns, "'text' column must be present"
    assert len(df) > 0, "Corpus should have records"
    assert not (df["text"].str.strip() == "").any(), "Empty narratives should be dropped"
    print(f"[PASS] [Person 2] Test Step 1 Passed (Loaded {len(df)} complaint narratives)")


def test_step2_to_lowercase():
    """Test Step 2: Converting text to lowercase."""
    sample_df = pd.DataFrame({"text": ["THE BRAKES FAILED AT HIGH SPEED!", "Engine Stalled"]})
    lowered_df = person2.to_lowercase(sample_df)
    
    assert "text_lower" in lowered_df.columns
    assert lowered_df.loc[0, "text_lower"] == "the brakes failed at high speed!"
    assert lowered_df.loc[1, "text_lower"] == "engine stalled"
    print("[PASS] [Person 2] Test Step 2 Passed (Lowercase conversion verified)")


def test_step3_remove_punct_and_spaces():
    """Test Step 3: Removing punctuation marks and redundant whitespaces."""
    raw_text = "  Sudden   acceleration!! While driving... [ABS warning].  "
    clean_text = person2.remove_punct_and_spaces(raw_text)
    
    # Should strip punctuation and reduce multiple spaces to a single space
    assert clean_text == "Sudden acceleration While driving ABS warning"
    print("[PASS] [Person 2] Test Step 3 Passed (Punctuation & extra spaces stripped)")


def test_step4_tokenize():
    """Test Step 4: Tokenizing cleaned text into word tokens."""
    text = "the brakes failed suddenly"
    tokens = person2.tokenize(text)
    
    assert isinstance(tokens, list), "Tokens should be a list"
    assert tokens == ["the", "brakes", "failed", "suddenly"]
    print("[PASS] [Person 2] Test Step 4 Passed (word_tokenize verified)")


def test_step5_remove_stopwords():
    """Test Step 5: Removing common English stop words."""
    tokens = ["the", "car", "was", "in", "and", "stopped", "at", "the", "light"]
    filtered = person2.remove_stopwords(tokens)
    
    assert "the" not in filtered
    assert "was" not in filtered
    assert "and" not in filtered
    assert "car" in filtered
    assert "stopped" in filtered
    assert "light" in filtered
    print("[PASS] [Person 2] Test Step 5 Passed (Stop words filtered correctly)")


def test_step6_lemmatize():
    """Test Step 6: Lemmatizing tokens to root dictionary forms."""
    tokens = ["brakes", "wheels", "failures", "complaints"]
    lemmas = person2.lemmatize(tokens)
    
    assert lemmas == ["brake", "wheel", "failure", "complaint"]
    print("[PASS] [Person 2] Test Step 6 Passed (WordNet lemmatization verified)")


def test_end_to_end_pipeline():
    """Test complete Person 2 pipeline on sample complaints."""
    raw_df = pd.DataFrame({
        "text": [
            "THE BRAKES FAILED ON THE HIGHWAY!!",
            "Smoke and fire came from the engine vents."
        ]
    })
    processed_df = person2.run_pipeline(raw_df)
    
    assert "tokens_lemma" in processed_df.columns
    assert "tokens_nostop" in processed_df.columns
    # Check that 'brakes' became 'brake'
    assert "brake" in processed_df.loc[0, "tokens_lemma"]
    assert "highway" in processed_df.loc[0, "tokens_lemma"]
    assert "the" not in processed_df.loc[0, "tokens_lemma"]
    print("[PASS] [Person 2] Test Full Pipeline Passed (All 6 steps end-to-end)")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("RUNNING PERSON 2 TESTS (Text Preprocessing & Normalization)")
    print("=" * 50)
    test_step1_load_corpus()
    test_step2_to_lowercase()
    test_step3_remove_punct_and_spaces()
    test_step4_tokenize()
    test_step5_remove_stopwords()
    test_step6_lemmatize()
    test_end_to_end_pipeline()
    print("\n[SUCCESS] ALL PERSON 2 TESTS PASSED SUCCESSFULLY!")
    print("=" * 50)
