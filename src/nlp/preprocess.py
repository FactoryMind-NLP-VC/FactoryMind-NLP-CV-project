# -*- coding: utf-8 -*-
"""
src/nlp/preprocess.py
=====================
Task 2: Text Feature Preparation for FactoryMind v2 Maintenance Tickets.
Extracts:
  1. TF-IDF features (word 1-2 grams + char 2-5 grams to handle Arabic & English)
     fitted strictly on train.csv only (zero test leakage) -> artifacts/tfidf_vectorizer.pkl
  2. Keras Tokenizer (num_words=5000, oov_token="<OOV>") fitted strictly on train.csv only,
     computes 95th percentile sequence length L, pads sequences -> artifacts/tokenizer.pkl,
     artifacts/X_train_seq.npy, artifacts/X_test_seq.npy, artifacts/y_train.npy, artifacts/y_test.npy.
"""

from pathlib import Path
from typing import List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from src.nlp.arabic import extract_ngrams

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def build_tfidf_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    output_path: Path = ARTIFACTS_DIR / "tfidf_vectorizer.pkl",
    max_features: int = 15000,
    min_df: int = 2,
) -> Tuple[TfidfVectorizer, any, any]:
    """
    Fits TfidfVectorizer strictly on train_texts only.
    Zero leakage into test_texts.
    """
    print(f"[Task 2] Fitting TF-IDF Vectorizer (word 1-2 + char 2-5 n-grams, max_features={max_features})...")
    
    vectorizer = TfidfVectorizer(
        analyzer=extract_ngrams,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
    )
    
    # Strictly fit on train only
    X_train_tfidf = vectorizer.fit_transform(train_texts)
    # Transform test without fitting
    X_test_tfidf = vectorizer.transform(test_texts)
    
    vocab_size = len(vectorizer.vocabulary_)
    print(f"  TF-IDF vocabulary size: {vocab_size:,} terms (Audit check <= 20,000: {'PASS' if vocab_size <= 20000 else 'FAIL'})")
    print(f"  X_train_tfidf shape: {X_train_tfidf.shape}")
    print(f"  X_test_tfidf shape:  {X_test_tfidf.shape}")
    
    # Save vectorizer artifact
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_path)
    print(f"  Saved TF-IDF Vectorizer to: {output_path}")
    
    return vectorizer, X_train_tfidf, X_test_tfidf


def build_sequence_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    y_train: np.ndarray,
    y_test: np.ndarray,
    artifacts_dir: Path = ARTIFACTS_DIR,
    num_words: int = 5000,
    oov_token: str = "<OOV>",
) -> Tuple[Tokenizer, np.ndarray, np.ndarray, int]:
    """
    Fits Keras Tokenizer strictly on train_texts only.
    Computes 95th percentile sequence length L and pads sequences.
    Exports artifacts/tokenizer.pkl, X_train_seq.npy, X_test_seq.npy,
    y_train.npy, and y_test.npy.
    """
    print(f"[Task 2] Fitting Keras Tokenizer (num_words={num_words}, oov_token='{oov_token}')...")
    
    tokenizer = Tokenizer(num_words=num_words, oov_token=oov_token)
    # Strictly fit on train texts only
    tokenizer.fit_on_texts(train_texts)
    
    train_seqs = tokenizer.texts_to_sequences(train_texts)
    test_seqs = tokenizer.texts_to_sequences(test_texts)
    
    # Compute 95th percentile length L
    train_lengths = [len(seq) for seq in train_seqs]
    L = int(np.percentile(train_lengths, 95))
    L = max(L, 20)  # Bound to reasonable minimum sequence length
    print(f"  95th percentile sequence length L: {L}")
    
    # Pad sequences
    X_train_seq = pad_sequences(train_seqs, maxlen=L, padding="post", truncating="post")
    X_test_seq = pad_sequences(test_seqs, maxlen=L, padding="post", truncating="post")
    
    print(f"  X_train_seq shape: {X_train_seq.shape}")
    print(f"  X_test_seq shape:  {X_test_seq.shape}")
    
    # Save artifacts
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tok_path = artifacts_dir / "tokenizer.pkl"
    joblib.dump(tokenizer, tok_path)
    
    np.save(artifacts_dir / "X_train_seq.npy", X_train_seq)
    np.save(artifacts_dir / "X_test_seq.npy", X_test_seq)
    np.save(artifacts_dir / "y_train.npy", y_train.astype(int))
    np.save(artifacts_dir / "y_test.npy", y_test.astype(int))
    
    print(f"  Saved tokenizer to: {tok_path}")
    print(f"  Saved sequence arrays and label targets to: {artifacts_dir}")
    
    return tokenizer, X_train_seq, X_test_seq, L


def main():
    train_csv = ARTIFACTS_DIR / "train.csv"
    test_csv = ARTIFACTS_DIR / "test.csv"
    
    if not train_csv.exists() or not test_csv.exists():
        from src.nlp.clean import prepare_dataset
        prepare_dataset()
        
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    
    col = "statement_clean" if "statement_clean" in train_df.columns else "statement"
    train_texts = train_df[col].astype(str)
    test_texts = test_df[col].astype(str)
    
    y_train = train_df["label"].values.astype(int)
    y_test = test_df["label"].values.astype(int)
    
    # 1. TF-IDF features
    build_tfidf_features(train_texts, test_texts)
    
    # 2. Sequence features
    build_sequence_features(train_texts, test_texts, y_train, y_test)


if __name__ == "__main__":
    main()
