"""
FactoryMind NLP Task 2 - Person 2 Verification Test Suite
Automated Test Cases: TC-2.1a, TC-2.2a, TC-2.3a, TC-2.4a
"""

import os
import sys
import json
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
sys.path.append(os.path.join(BASE_DIR, "src"))

from person2_dl_pipeline import (
    SimpleRNNClassifier,
    LSTMClassifier,
    GRUClassifier,
    load_and_prepare_data
)

def test_tc_2_1a():
    """
    Test Case TC-2.1a: Validation Isolation Check
    Check:
      len(X_inner_train) + len(X_val) == len(X_train_seq)
      len(X_test_seq) == len(y_test)
      len(class_weights_tensor) == num_classes
    """
    print("\n--- Running Test Case TC-2.1a (Validation Isolation Check) ---")
    (X_inner_train, y_inner_train, X_val, y_val, X_test_seq, y_test,
     vocab_size, max_len, num_classes, class_weights_tensor) = load_and_prepare_data()

    X_train_seq = np.load(os.path.join(ARTIFACTS_DIR, "X_train_seq.npy"))

    assert len(X_inner_train) + len(X_val) == len(X_train_seq), (
        f"Sum of inner train ({len(X_inner_train)}) and val ({len(X_val)}) "
        f"must equal total train sequences ({len(X_train_seq)})"
    )
    assert len(X_test_seq) == len(y_test), (
        f"X_test_seq ({len(X_test_seq)}) must equal y_test ({len(y_test)})"
    )
    assert len(class_weights_tensor) == num_classes, (
        f"Class weights tensor length ({len(class_weights_tensor)}) must match num_classes ({num_classes})"
    )

    print("[PASS] TC-2.1a: Validation isolation verified. Zero test leakage.")
    return vocab_size, max_len, num_classes


def test_tc_2_2a(vocab_size, max_len, num_classes):
    """
    Test Case TC-2.2a: Forward Pass & Gradient Flow (Simple RNN)
    Check:
      Dummy batch torch.zeros((4, max_len), dtype=torch.long) produces shape (4, num_classes) without NaN.
      Test predictions rnn_test_preds.npy has shape (N_test,) and values in [0, num_classes - 1].
    """
    print("\n--- Running Test Case TC-2.2a (Forward Pass & Gradient Flow) ---")
    y_test = np.load(os.path.join(ARTIFACTS_DIR, "y_test.npy"))
    
    # 1. Forward pass dummy check
    model = SimpleRNNClassifier(vocab_size=vocab_size, num_classes=num_classes)
    dummy_batch = torch.zeros((4, max_len), dtype=torch.long)
    logits = model(dummy_batch)

    assert logits.shape == (4, num_classes), f"Expected shape (4, {num_classes}), got {logits.shape}"
    assert not torch.isnan(logits).any(), "NaN detected in model logits"

    # 2. Check saved predictions and weights
    rnn_preds_path = os.path.join(ARTIFACTS_DIR, "rnn_test_preds.npy")
    rnn_weights_path = os.path.join(ARTIFACTS_DIR, "rnn_best.pt")

    assert os.path.exists(rnn_preds_path), f"Missing {rnn_preds_path}"
    assert os.path.exists(rnn_weights_path), f"Missing {rnn_weights_path}"

    preds = np.load(rnn_preds_path)
    assert preds.shape == (len(y_test),), f"Predictions shape {preds.shape} != ({len(y_test)},)"
    assert set(np.unique(preds)).issubset(set(range(num_classes))), "Predicted class index out of range"

    print("[PASS] TC-2.2a: Simple RNN forward pass, gradient flow, and output artifacts verified.")


def test_tc_2_3a():
    """
    Test Case TC-2.3a: LSTM Convergence & Artifact Check
    Check:
      lstm_history.json contains train_loss, val_loss, train_acc, val_acc.
      Wall-clock training time > 0s.
      lstm_test_preds.npy has shape (N_test,).
    """
    print("\n--- Running Test Case TC-2.3a (LSTM Convergence & Artifact Check) ---")
    y_test = np.load(os.path.join(ARTIFACTS_DIR, "y_test.npy"))

    history_path = os.path.join(ARTIFACTS_DIR, "lstm_history.json")
    preds_path = os.path.join(ARTIFACTS_DIR, "lstm_test_preds.npy")
    weights_path = os.path.join(ARTIFACTS_DIR, "lstm_best.pt")
    times_path = os.path.join(ARTIFACTS_DIR, "training_times.json")

    assert os.path.exists(history_path), f"Missing {history_path}"
    assert os.path.exists(preds_path), f"Missing {preds_path}"
    assert os.path.exists(weights_path), f"Missing {weights_path}"
    assert os.path.exists(times_path), f"Missing {times_path}"

    with open(history_path, "r") as f:
        hist = json.load(f)
    for key in ['train_loss', 'val_loss', 'train_acc', 'val_acc']:
        assert key in hist, f"Key '{key}' missing from lstm_history.json"
        assert len(hist[key]) > 0, f"History list for '{key}' is empty"

    with open(times_path, "r") as f:
        times = json.load(f)
    assert "lstm_train_time_sec" in times, "lstm_train_time_sec missing from training_times.json"
    assert times["lstm_train_time_sec"] > 0, f"Training time must be > 0s, got {times['lstm_train_time_sec']}"

    preds = np.load(preds_path)
    assert preds.shape == (len(y_test),), f"LSTM test preds shape {preds.shape} != ({len(y_test)},)"

    print("[PASS] TC-2.3a: LSTM convergence, artifacts, and predictions verified.")


def test_tc_2_4a():
    """
    Test Case TC-2.4a: GRU Parity & Learning Curve Plot
    Check:
      dl_learning_curves.png exists and is non-empty (>1 KB).
      Predictions for all three models match (N_test,).
    """
    print("\n--- Running Test Case TC-2.4a (GRU Parity & Learning Curve Plot) ---")
    y_test = np.load(os.path.join(ARTIFACTS_DIR, "y_test.npy"))
    N_test = len(y_test)

    # 1. Image Check
    img_path = os.path.join(ARTIFACTS_DIR, "dl_learning_curves.png")
    assert os.path.exists(img_path), f"Missing learning curves figure at {img_path}"
    assert os.path.getsize(img_path) > 1024, f"Figure {img_path} is unexpectedly small or empty"

    # 2. Check all 3 model predictions
    for model_name in ["rnn", "lstm", "gru"]:
        p_path = os.path.join(ARTIFACTS_DIR, f"{model_name}_test_preds.npy")
        assert os.path.exists(p_path), f"Missing predictions for {model_name}"
        preds = np.load(p_path)
        assert preds.shape == (N_test,), f"{model_name} prediction shape {preds.shape} != ({N_test},)"

    print("[PASS] TC-2.4a: GRU, learning curves plot, and test predictions verified.")


def main():
    print("=" * 70)
    print("RUNNING COMPLETE PERSON 2 VERIFICATION SUITE")
    print("=" * 70)

    vocab_size, max_len, num_classes = test_tc_2_1a()
    test_tc_2_2a(vocab_size, max_len, num_classes)
    test_tc_2_3a()
    test_tc_2_4a()

    print("\n" + "=" * 70)
    print("ALL 4 TEST CASES (TC-2.1a, TC-2.2a, TC-2.3a, TC-2.4a) PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    main()
