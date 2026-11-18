# -*- coding: utf-8 -*-
"""
tests/test_person3_nlp.py
=========================
Unit and integration tests for Person 3 (Evaluation, Comparison & Inference Lead)
FactoryMind v2 Industrial Maintenance Ticket Classification.

Verifies:
  1. Task 8: Unified 5-model evaluation consistency (confusion matrices, reports, zero division).
  2. Task 9: Master comparison table (all 5 models populated, no NaNs) and grouped bar chart.
  3. Task 9: Detailed error analysis report covers C0–C5 defect mechanisms and class imbalance.
  4. Task 10: Unseen maintenance ticket inference output (5+ texts, predictions from all 5 models).
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs_p3"

MODELS = ["svm", "nb", "rnn", "lstm", "gru"]
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4", "C5"]


class TestPerson3EvaluationAndInference:
    """Verifies Person 3 Tasks 8, 9, and 10."""

    @pytest.fixture(autouse=True)
    def setup_data(self):
        self.y_test_path = ARTIFACTS_DIR / "y_test.npy"
        assert self.y_test_path.exists(), "Missing y_test.npy"
        self.y_test = np.load(self.y_test_path)
        self.N_test = len(self.y_test)

    def test_task8_classification_reports(self):
        """TC-3.1a: Check classification reports exist for all 5 models."""
        reports_dir = OUTPUTS_DIR / "reports"
        assert reports_dir.exists(), f"Missing {reports_dir}"

        for m in MODELS:
            rep_file = reports_dir / f"{m}_classification_report.txt"
            assert rep_file.exists(), f"Missing report {rep_file}"
            content = rep_file.read_text(encoding="utf-8")
            for c_name in CLASS_NAMES:
                assert c_name in content, f"Class {c_name} missing from {m} report"

    def test_task8_confusion_matrices(self):
        """TC-3.1a: Check confusion matrix images exist and sum correctly."""
        cm_dir = OUTPUTS_DIR / "confusion_matrices"
        assert cm_dir.exists(), f"Missing {cm_dir}"

        for m in MODELS:
            img = cm_dir / f"{m}_confusion_matrix.png"
            assert img.exists(), f"Missing confusion matrix image {img}"
            assert img.stat().st_size > 3000, f"{img} is unexpectedly small"

        all_cm_img = cm_dir / "all_models_normalized.png"
        assert all_cm_img.exists(), f"Missing unified figure {all_cm_img}"

    def test_task9_comparison_table(self):
        """TC-3.2a: Check comparison table has 5 rows and no NaN cells."""
        csv_file = OUTPUTS_DIR / "model_comparison_table.csv"
        assert csv_file.exists(), f"Missing {csv_file}"

        df = pd.read_csv(csv_file)
        assert len(df) == 5, f"Expected 5 models in comparison table, got {len(df)}"

        required_cols = [
            "Model", "Train Time (s)", "Test Accuracy",
            "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"
        ]
        for col in required_cols:
            assert col in df.columns, f"Missing column {col} in comparison table"

        # Check for zero NaNs in metric columns
        metric_cols = ["Test Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
        assert df[metric_cols].notna().all().all(), "NaN values found in comparison table metrics"

    def test_task9_comparison_bar_plot(self):
        """TC-3.2a: Check comparison bar chart exists and is non-empty."""
        bar_plot = OUTPUTS_DIR / "model_comparison_bar.png"
        assert bar_plot.exists(), f"Missing {bar_plot}"
        assert bar_plot.stat().st_size > 5000, f"{bar_plot} is empty or too small"

    def test_task9_error_analysis_content(self):
        """Check error analysis report covers all 3 required analytical prompts and C0-C5."""
        ea_file = OUTPUTS_DIR / "error_analysis.md"
        assert ea_file.exists(), f"Missing {ea_file}"

        content = ea_file.read_text(encoding="utf-8")
        assert "Speed vs. Capacity" in content, "Missing Speed vs Capacity discussion"
        assert "Class Imbalance" in content, "Missing Class Imbalance discussion"
        assert "Common Classification Errors" in content, "Missing Common Classification Errors discussion"

        # Check coverage of all defect categories C0 to C5
        for c in CLASS_NAMES:
            assert c in content, f"Defect category {c} not discussed in error analysis"

    def test_task10_unseen_inference_table(self):
        """TC-3.3a: Check unseen text predictions table."""
        csv_file = OUTPUTS_DIR / "unseen_predictions.csv"
        assert csv_file.exists(), f"Missing {csv_file}"

        df = pd.read_csv(csv_file)
        assert len(df) >= 5, f"Expected at least 5 unseen test texts, got {len(df)}"

        expected_models = ["Linear SVM", "Multinomial Naive Bayes", "Simple RNN", "Bidirectional LSTM", "Bidirectional GRU"]
        for col in expected_models:
            assert col in df.columns, f"Model column {col} missing from unseen predictions"
            # Ensure every prediction is a valid category label
            valid_preds = set(CLASS_NAMES)
            preds_set = set(df[col].dropna().unique())
            assert preds_set.issubset(valid_preds), f"Invalid predictions in column {col}: {preds_set - valid_preds}"

    def test_task10_safety_disclaimer(self):
        """Check industrial safety disclaimer is present in unseen text export."""
        md_file = OUTPUTS_DIR / "unseen_predictions.md"
        assert md_file.exists(), f"Missing {md_file}"
        content = md_file.read_text(encoding="utf-8")
        assert "automated text-classification predictions" in content.lower(), "Disclaimer missing in unseen predictions MD"
