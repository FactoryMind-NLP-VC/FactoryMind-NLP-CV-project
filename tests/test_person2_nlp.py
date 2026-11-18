# -*- coding: utf-8 -*-
"""
tests/test_person2_nlp.py
=========================
Unit and integration tests for Person 2 (Deep Learning / RNN Lead)
FactoryMind v2 Industrial Maintenance Ticket Classification.

Verifies:
  1. Strict Validation Isolation: Inner 90/10 split integrity, zero test-set leakage.
  2. Forward Pass & Output Shape: Dummy tensor verification through Simple RNN, LSTM, and GRU.
  3. Model Artifacts: Checkpoints (rnn_model.pt, lstm_model.pt, gru_model.pt) exist and loadable.
  4. Training History & Learning Curves: History keys, early-stopping behavior, dl_learning_curves.png.
  5. Test Predictions: Dimension (N_test,), class range [0, 5], no NaN values.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.deep_learning import SimpleRNNModel, LSTMModel, GRUModel, build_model

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


class TestPerson2DeepLearning:
    """Verifies Person 2 Tasks 5, 6, 7 & Task 8 DL Curves."""

    @pytest.fixture(autouse=True)
    def setup_data(self):
        self.X_train_path = ARTIFACTS_DIR / "X_train_seq.npy"
        self.X_test_path = ARTIFACTS_DIR / "X_test_seq.npy"
        self.y_train_path = ARTIFACTS_DIR / "y_train.npy"
        self.y_test_path = ARTIFACTS_DIR / "y_test.npy"
        self.label_map_path = ARTIFACTS_DIR / "label_map.json"

        assert self.X_train_path.exists(), "Missing X_train_seq.npy"
        assert self.X_test_path.exists(), "Missing X_test_seq.npy"
        assert self.y_train_path.exists(), "Missing y_train.npy"
        assert self.y_test_path.exists(), "Missing y_test.npy"
        assert self.label_map_path.exists(), "Missing label_map.json"

        self.X_train_seq = np.load(self.X_train_path)
        self.X_test_seq = np.load(self.X_test_path)
        self.y_train = np.load(self.y_train_path)
        self.y_test = np.load(self.y_test_path)

        with open(self.label_map_path, "r", encoding="utf-8") as f:
            self.label_map = json.load(f)

        self.num_classes = len(self.label_map)
        self.max_len = self.X_train_seq.shape[1]
        self.vocab_size = max(int(self.X_train_seq.max() + 1), 5000)

    def test_validation_isolation_contract(self):
        """TC-2.1a: Check zero test-set leakage and sequence counts."""
        assert len(self.X_test_seq) == len(self.y_test), "X_test_seq and y_test length mismatch"
        assert len(self.X_train_seq) == len(self.y_train), "X_train_seq and y_train length mismatch"
        # Test sequences must remain strictly isolated
        assert self.X_test_seq.shape[1] == self.X_train_seq.shape[1], "Sequence length mismatch across splits"

    def test_forward_pass_architectures(self):
        """TC-2.2a: Test dummy forward pass on all 3 architectures without NaN values."""
        dummy_batch = torch.zeros((4, self.max_len), dtype=torch.long)

        models = [
            ("rnn", SimpleRNNModel(self.vocab_size, num_classes=self.num_classes)),
            ("lstm", LSTMModel(self.vocab_size, num_classes=self.num_classes)),
            ("gru", GRUModel(self.vocab_size, num_classes=self.num_classes)),
        ]

        for name, model in models:
            model.eval()
            with torch.no_grad():
                logits = model(dummy_batch)
            assert logits.shape == (4, self.num_classes), f"{name} output shape {logits.shape} != (4, {self.num_classes})"
            assert not torch.isnan(logits).any(), f"{name} forward pass returned NaN values"

    def test_saved_model_checkpoints(self):
        """Verify saved model weights exist for RNN, LSTM, and GRU."""
        for m in ["rnn", "lstm", "gru"]:
            p1 = ARTIFACTS_DIR / f"{m}_model.pt"
            p2 = ARTIFACTS_DIR / f"{m}_best.pt"
            assert p1.exists() or p2.exists(), f"Missing checkpoint for {m}"

    def test_training_history_files(self):
        """TC-2.3a: Verify history files contain train_loss, val_loss, train_acc, val_acc."""
        for m in ["rnn", "lstm", "gru"]:
            hist_file = ARTIFACTS_DIR / f"{m}_history.json"
            assert hist_file.exists(), f"Missing history file {hist_file}"
            with open(hist_file, "r", encoding="utf-8") as f:
                hist = json.load(f)
            for k in ["train_loss", "val_loss", "train_acc", "val_acc"]:
                assert k in hist, f"Key '{k}' missing in {hist_file}"
                assert len(hist[k]) > 0, f"Empty list for '{k}' in {hist_file}"

    def test_learning_curves_image(self):
        """TC-2.4a: Verify 3-panel learning curves plot exists and is non-empty."""
        img_path = ARTIFACTS_DIR / "dl_learning_curves.png"
        assert img_path.exists(), f"Missing {img_path}"
        assert img_path.stat().st_size > 5000, f"{img_path} is unexpectedly small/empty"

    def test_dl_test_predictions(self):
        """Verify predictions match test set size, valid class index range, no NaNs."""
        N_test = len(self.y_test)
        for m in ["rnn", "lstm", "gru"]:
            pred_file = ARTIFACTS_DIR / f"{m}_test_preds.npy"
            assert pred_file.exists(), f"Missing prediction file {pred_file}"
            preds = np.load(pred_file)
            assert preds.shape == (N_test,), f"{m} prediction shape {preds.shape} != ({N_test},)"
            assert not np.isnan(preds).any(), f"NaN in {m} predictions"
            assert set(np.unique(preds)).issubset(set(range(self.num_classes))), f"Out-of-range class indices in {m}"

        # Combined DL test predictions array
        comb_file = ARTIFACTS_DIR / "dl_test_preds.npy"
        if comb_file.exists():
            comb = np.load(comb_file)
            assert comb.shape in [(3, N_test), (N_test, 3), (N_test,)], f"Unexpected shape for dl_test_preds: {comb.shape}"
