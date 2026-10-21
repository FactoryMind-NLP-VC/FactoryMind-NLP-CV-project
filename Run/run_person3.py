# -*- coding: utf-8 -*-
"""
Execution Runner for Person 3: AI Model Sequence & Target Engineering Lead
Task 4 (Sequence Engine & Tensor Engineering):
  - Step 1: Ingest preprocessed, lemmatized tokens from Person 2 (data/processed/nhtsa_tokens.pkl)
  - Step 2: Fit Keras Tokenizer on word tokens & convert to integer sequences
  - Step 3: Scan and filter zero-length sequences to prevent neural network input errors
  - Step 4: Pad sequences with pad_sequences(maxlen=50, padding='post') into uniform 2D numpy arrays
  - Step 5: Encode target class labels and verify model prediction decoding back to text

Usage:
    python run_person3.py
"""

import sys
import json
import pathlib
import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.sequencing.sequence_engine import (
    step1_receive_tokens,
    step2_fit_and_encode,
    step3_check_empty_sequences,
    step4_pad_sequences,
    step5_encode_targets,
    step5_decode_predictions,
)


def run():
    print("=" * 65)
    print("RUNNING PERSON 3: SEQUENCE & TARGET ENGINEERING PIPELINE")
    print("=" * 65)

    tokens_file = PROJECT_ROOT / "data" / "processed" / "nhtsa_tokens.pkl"
    
    # If Person 2's output doesn't exist yet, run Person 2 first
    if not tokens_file.exists():
        print("[INFO] Person 2's nhtsa_tokens.pkl not found. Running Person 2 runner first...")
        import run_person2
        run_person2.run()

    # Load hand-off from Person 2
    print(f"\n[Step 1] Loading preprocessed tokens from {tokens_file.relative_to(PROJECT_ROOT)}...")
    df_tokens = pd.read_pickle(tokens_file)
    
    # Extract lemmatized token lists and target component labels
    raw_tokens = df_tokens["tokens_lemma"].tolist()
    
    # Extract target class: use 'components' if available, otherwise 'comp_desc'
    if "components" in df_tokens.columns:
        raw_labels = df_tokens["components"].fillna("UNKNOWN").astype(str).tolist()
    elif "comp_desc" in df_tokens.columns:
        raw_labels = df_tokens["comp_desc"].fillna("UNKNOWN").astype(str).tolist()
    else:
        raw_labels = ["COMPONENT"] * len(raw_tokens)

    # Step 1: Ingest and validate tokens
    tokens, labels = step1_receive_tokens(raw_tokens, raw_labels)

    # Step 2: Fit Tokenizer and convert to sequences
    print("\n--- [Step 2] Fitting Keras Tokenizer ---")
    tokenizer, sequences = step2_fit_and_encode(tokens)

    # Step 3: Check & drop empty sequences
    print("\n--- [Step 3] Filtering Empty Sequences ---")
    clean_sequences, clean_labels = step3_check_empty_sequences(sequences, labels, strategy="drop")

    # Step 4: Pad sequences to fixed length
    print("\n--- [Step 4] Padding Sequences ---")
    MAXLEN = 50
    X = step4_pad_sequences(clean_sequences, maxlen=MAXLEN, padding="post", truncating="post")

    # Step 5: Encode target labels and demonstrate prediction decoding
    print("\n--- [Step 5] Target Encoding & Decoding ---")
    encoder, y = step5_encode_targets(clean_labels)
    
    # Simulate model prediction decoding on sample batch
    sample_preds = y[:3]
    decoded_sample = step5_decode_predictions(encoder, sample_preds)

    # Save output tensors and tokenizer config
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(out_dir / "nhtsa_padded_X.npy", X)
    np.save(out_dir / "nhtsa_encoded_y.npy", y)
    
    tokenizer_json = tokenizer.to_json()
    (out_dir / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")

    print("\n" + "=" * 65)
    print("[SUCCESS] Person 3 pipeline executed cleanly!")
    print(f"  Input Tensor (X) shape   : {X.shape} (samples, maxlen={MAXLEN})")
    print(f"  Target Array (y) shape   : {y.shape}")
    print(f"  Vocabulary Size          : {len(tokenizer.word_index) + 1}")
    print(f"  Target Classes Count     : {len(encoder.classes_)}")
    print(f"  Sample Prediction Decode : {decoded_sample}")
    print("Saved Artifacts:")
    print(f"  - data/processed/nhtsa_padded_X.npy")
    print(f"  - data/processed/nhtsa_encoded_y.npy")
    print(f"  - data/processed/tokenizer.json")
    print("=" * 65)


if __name__ == "__main__":
    run()
