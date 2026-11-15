# -*- coding: utf-8 -*-
"""
task2_features.py
=================
FactoryMind v2 — NLP Mental Health Classification
Person 1: Data & Classical ML Lead — Task 2

Feature Engineering (zero test-set leakage):

  A) Classical TF-IDF Features
     - TfidfVectorizer(ngram_range=(1,2), max_features=20000, sublinear_tf=True)
     - Fit + transform on train['statement_clean'] only
     - Transform (not fit) on test['statement_clean']
     - Saves: models/mental_health/tfidf_vectorizer.pkl
              data/processed/mental_health/X_train_tfidf.npz  (sparse)
              data/processed/mental_health/X_test_tfidf.npz   (sparse)

  B) Deep-Learning Sequence Features
     - Keras Tokenizer(num_words=20000, oov_token='<OOV>')
     - Fit strictly on train['statement_clean']
     - max_len = 95th-percentile of training sequence lengths (≈150)
     - pad_sequences with padding='post', truncating='post'
     - Saves: models/mental_health/seq_tokenizer.pkl
              data/processed/mental_health/X_train_seq.npy
              data/processed/mental_health/X_test_seq.npy

Usage:
    python src/nlp_mental_health/task2_features.py
    # (expects train.csv / test.csv already written by task1_prepare.py)
"""

import pathlib
import pickle

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.preprocessing.text import Tokenizer      # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR     = PROJECT_ROOT / "data" / "processed" / "mental_health"
MODEL_DIR    = PROJECT_ROOT / "models" / "mental_health"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV    = DATA_DIR / "train.csv"
TEST_CSV     = DATA_DIR / "test.csv"

TFIDF_PKL    = MODEL_DIR / "tfidf_vectorizer.pkl"
X_TRAIN_TFIDF_NPZ = DATA_DIR / "X_train_tfidf.npz"
X_TEST_TFIDF_NPZ  = DATA_DIR / "X_test_tfidf.npz"

SEQ_TOK_PKL  = MODEL_DIR / "seq_tokenizer.pkl"
X_TRAIN_SEQ  = DATA_DIR / "X_train_seq.npy"
X_TEST_SEQ   = DATA_DIR / "X_test_seq.npy"


# ---------------------------------------------------------------------------
# A. Classical TF-IDF
# ---------------------------------------------------------------------------

def build_tfidf(train_texts: pd.Series,
                test_texts:  pd.Series) -> tuple:
    """
    Fit TF-IDF on training set only, transform both splits.
    Returns (vectorizer, X_train_tfidf, X_test_tfidf).
    """
    print("\n[Task 2-A] Building TF-IDF features …")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20_000,
        sublinear_tf=True,
    )
    # FIT only on training texts
    X_train = vectorizer.fit_transform(train_texts)
    # TRANSFORM (never fit) on test texts → zero leakage
    X_test  = vectorizer.transform(test_texts)

    print(f"  Vocabulary size  : {len(vectorizer.vocabulary_):,}")
    print(f"  X_train_tfidf    : {X_train.shape}  (sparse {X_train.nnz:,} nnz)")
    print(f"  X_test_tfidf     : {X_test.shape}   (sparse {X_test.nnz:,} nnz)")

    # Persist
    with open(TFIDF_PKL, "wb") as fh:
        pickle.dump(vectorizer, fh)
    print(f"  Saved → {TFIDF_PKL}")

    scipy.sparse.save_npz(str(X_TRAIN_TFIDF_NPZ), X_train)
    scipy.sparse.save_npz(str(X_TEST_TFIDF_NPZ),  X_test)
    print(f"  Saved → {X_TRAIN_TFIDF_NPZ}")
    print(f"  Saved → {X_TEST_TFIDF_NPZ}")

    return vectorizer, X_train, X_test


# ---------------------------------------------------------------------------
# B. Deep-Learning Sequence Features
# ---------------------------------------------------------------------------

def build_sequences(train_texts: pd.Series,
                    test_texts:  pd.Series) -> tuple:
    """
    Fit a Keras Tokenizer on the training corpus, convert texts to padded
    integer sequences.  max_len = 95th-percentile train length (floored at 50,
    capped at 300 for memory sanity).
    Returns (tokenizer, X_train_seq, X_test_seq, max_len).
    """
    print("\n[Task 2-B] Building deep-learning sequence features …")
    tokenizer = Tokenizer(num_words=20_000, oov_token="<OOV>")
    # FIT only on training texts
    tokenizer.fit_on_texts(train_texts.tolist())

    vocab_size = min(len(tokenizer.word_index) + 1, 20_000)
    print(f"  Vocabulary (capped at 20k): {vocab_size:,} tokens")

    # Convert to integer sequences
    train_seqs = tokenizer.texts_to_sequences(train_texts.tolist())
    test_seqs  = tokenizer.texts_to_sequences(test_texts.tolist())

    # 95th-percentile length of training sequences
    train_lens = [len(s) for s in train_seqs]
    p95        = int(np.percentile(train_lens, 95))
    max_len    = max(50, min(p95, 300))   # guard rails
    print(f"  95th-percentile train length : {p95}  →  max_len = {max_len}")

    # Pad / truncate
    X_train = pad_sequences(train_seqs, maxlen=max_len,
                            padding="post", truncating="post")
    X_test  = pad_sequences(test_seqs,  maxlen=max_len,
                            padding="post", truncating="post")

    print(f"  X_train_seq shape : {X_train.shape}")
    print(f"  X_test_seq  shape : {X_test.shape}")

    # Persist
    with open(SEQ_TOK_PKL, "wb") as fh:
        pickle.dump(tokenizer, fh)
    print(f"  Saved → {SEQ_TOK_PKL}")

    np.save(str(X_TRAIN_SEQ), X_train)
    np.save(str(X_TEST_SEQ),  X_test)
    print(f"  Saved → {X_TRAIN_SEQ}")
    print(f"  Saved → {X_TEST_SEQ}")

    return tokenizer, X_train, X_test, max_len


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> dict:
    print("=" * 65)
    print("TASK 2 — Feature Engineering")
    print("=" * 65)

    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        sys.exit("[ERROR] train.csv / test.csv not found — run task1_prepare.py first.")

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    train_texts = train_df["statement_clean"].fillna("").astype(str)
    test_texts  = test_df["statement_clean"].fillna("").astype(str)

    vectorizer, X_train_tfidf, X_test_tfidf = build_tfidf(train_texts, test_texts)
    tokenizer, X_train_seq, X_test_seq, max_len = build_sequences(train_texts, test_texts)

    print("\n[Task 2] COMPLETE ✓")
    return {
        "vectorizer":    vectorizer,
        "X_train_tfidf": X_train_tfidf,
        "X_test_tfidf":  X_test_tfidf,
        "tokenizer":     tokenizer,
        "X_train_seq":   X_train_seq,
        "X_test_seq":    X_test_seq,
        "max_len":       max_len,
    }


if __name__ == "__main__":
    import sys
    main()
