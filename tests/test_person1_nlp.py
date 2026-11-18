# -*- coding: utf-8 -*-
"""
tests/test_person1_nlp.py
=========================
Unit and integration tests for Person 1 (Data & Classical ML Lead)
FactoryMind v2 Industrial Maintenance Ticket Classification.

Verifies:
  1. Shared dataset hygiene: zero nulls, zero empty strings, zero train/test duplicates,
     exact 80/20 stratified split, and negation preservation.
  2. Arabic normalization and language detection (diacritics, tatweel, alef, digits, en/ar/mixed).
  3. Feature extraction: TF-IDF vectorizer vocabulary audit and exact shapes of padded sequences.
  4. Classical baselines: SVM and Naive Bayes model loading, predictions, and metric thresholds.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import numpy as np
import pandas as pd
import pytest

from src.nlp.arabic import detect_lang, extract_ngrams, normalize_ar
from src.nlp.clean import clean_ticket_text

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"


class TestDatasetHygieneAndSplits:
    """Verifies Task 1: Dataset generation, cleaning, and train/test splits."""

    @pytest.fixture(autouse=True)
    def setup_files(self):
        self.train_path = ARTIFACTS_DIR / "train.csv"
        self.test_path = ARTIFACTS_DIR / "test.csv"
        self.label_map_path = ARTIFACTS_DIR / "label_map.json"

        assert self.train_path.exists(), f"Missing {self.train_path}"
        assert self.test_path.exists(), f"Missing {self.test_path}"
        assert self.label_map_path.exists(), f"Missing {self.label_map_path}"

        self.train_df = pd.read_csv(self.train_path)
        self.test_df = pd.read_csv(self.test_path)
        with open(self.label_map_path, "r", encoding="utf-8") as f:
            self.label_map = json.load(f)

    def test_zero_nulls(self):
        """Ensure zero missing/null values across train and test splits."""
        train_nulls = self.train_df.isnull().sum().sum()
        test_nulls = self.test_df.isnull().sum().sum()
        assert train_nulls == 0, f"train.csv contains {train_nulls} null values"
        assert test_nulls == 0, f"test.csv contains {test_nulls} null values"

    def test_zero_empty_strings(self):
        """Ensure no blank or whitespace-only statements exist."""
        clean_col = "statement_clean" if "statement_clean" in self.train_df.columns else "statement"
        train_empty = (self.train_df[clean_col].astype(str).str.strip() == "").sum()
        test_empty = (self.test_df[clean_col].astype(str).str.strip() == "").sum()
        assert train_empty == 0, f"train.csv contains {train_empty} empty strings"
        assert test_empty == 0, f"test.csv contains {test_empty} empty strings"

    def test_zero_duplicate_statements_across_splits(self):
        """Ensure zero leakage / zero statement overlap between train and test."""
        clean_col = "statement_clean" if "statement_clean" in self.train_df.columns else "statement"
        train_statements = set(self.train_df[clean_col].astype(str))
        test_statements = set(self.test_df[clean_col].astype(str))
        overlap = train_statements & test_statements
        assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} overlapping statements!"

    def test_stratified_80_20_split_ratio(self):
        """Verify split is within 80/20 target with <= 0.5% tolerance."""
        tot = len(self.train_df) + len(self.test_df)
        test_share = len(self.test_df) / tot
        assert abs(test_share - 0.20) < 0.005, f"Test share {test_share:.4f} violates 80/20 split"

    def test_all_classes_represented_equally(self):
        """Ensure all 6 classes C0 to C5 are present and stratified."""
        expected_classes = {"C0", "C1", "C2", "C3", "C4", "C5"}
        assert set(self.label_map.keys()) == expected_classes
        assert set(self.train_df["category"].unique()) == expected_classes
        assert set(self.test_df["category"].unique()) == expected_classes

        # Verify equal stratification
        status_col = "status" if "status" in self.train_df.columns else "category"
        ra = self.train_df[status_col].value_counts(normalize=True)
        rb = self.test_df[status_col].value_counts(normalize=True).reindex(ra.index)
        max_diff = float((ra - rb).abs().max())
        assert max_diff <= 0.005, f"Class distributions differ by {max_diff:.4f}"

    def test_negation_preservation_in_cleaning(self):
        """Verify negation tokens are strictly preserved during text cleaning."""
        en_negation = "Capper head is not sealing and no caps are tightening, never in spec."
        ar_negation = "الغطا مش راكب على الازازة ومفيش عزم كافي خالص"

        clean_en = clean_ticket_text(en_negation)
        clean_ar = clean_ticket_text(ar_negation)

        assert "not" in clean_en
        assert "no" in clean_en
        assert "never" in clean_en
        assert "مش" in clean_ar
        assert "مفيش" in clean_ar


class TestArabicNormalizationAndDetection:
    """Verifies Task 2: Arabic text normalization and language identification."""

    def test_diacritics_removal(self):
        text_with_tashkeel = "تَسْرِيبٌ فِي الخَطِّ رَقْم ٣"
        normalized = normalize_ar(text_with_tashkeel)
        assert "تَسْرِيبٌ" not in normalized
        assert "تسريب في الخط رقم 3" in normalized

    def test_tatweel_removal(self):
        text_with_tatweel = "مـشـكـلـة فـي كـامـيـرا الـفـحـص"
        normalized = normalize_ar(text_with_tatweel)
        assert "ـ" not in normalized
        assert "مشكله في كاميرا الفحص" in normalized

    def test_alef_and_letter_normalization(self):
        text = "إصلاح أجهزة آلة ٱرتفاع"
        normalized = normalize_ar(text)
        assert "إ" not in normalized and "أ" not in normalized and "آ" not in normalized
        assert "اصلاح اجهزه اله ارتفاع" == normalized

    def test_arabic_indic_digit_conversion(self):
        text = "خط رقم ١٢ ومحطة رقم ٤٥٦"
        normalized = normalize_ar(text)
        assert "١٢" not in normalized and "12" in normalized
        assert "٤٥٦" not in normalized and "456" in normalized

    def test_language_detection(self):
        en_sample = "Main conveyor motor vibration alarm on line 4"
        ar_sample = "صوت عالي في الموتور ومفيش اي اشارة واضحة للعطل"
        mixed_sample = "الـ vision inspection camera مطلعة false rejects كتير على line 2"

        assert detect_lang(en_sample) == "en"
        assert detect_lang(ar_sample) == "ar"
        assert detect_lang(mixed_sample) == "mixed"


class TestFeatureExtractionAndSequences:
    """Verifies Task 2: TF-IDF vectorizer and sequence tokenization artifacts."""

    def test_tfidf_vectorizer_properties(self):
        tfidf_path = ARTIFACTS_DIR / "tfidf_vectorizer.pkl"
        assert tfidf_path.exists(), f"Missing {tfidf_path}"
        vec = joblib.load(tfidf_path)

        # Audit check: vocab size must be <= 20,000
        vocab_size = len(vec.vocabulary_)
        assert vocab_size <= 20000, f"TF-IDF vocabulary {vocab_size} > 20000"

        # Check vectorization works on sample industrial query
        sample = ["Line 3 capper head tilted and cap loose"]
        X_sample = vec.transform(sample)
        assert X_sample.shape[0] == 1
        assert X_sample.shape[1] == vocab_size

    def test_sequence_arrays_and_shapes(self):
        X_train_path = ARTIFACTS_DIR / "X_train_seq.npy"
        X_test_path = ARTIFACTS_DIR / "X_test_seq.npy"
        y_train_path = ARTIFACTS_DIR / "y_train.npy"
        y_test_path = ARTIFACTS_DIR / "y_test.npy"
        tok_path = ARTIFACTS_DIR / "tokenizer.pkl"

        for p in [X_train_path, X_test_path, y_train_path, y_test_path, tok_path]:
            assert p.exists(), f"Missing {p}"

        X_train = np.load(X_train_path)
        X_test = np.load(X_test_path)
        y_train = np.load(y_train_path)
        y_test = np.load(y_test_path)

        train_df = pd.read_csv(ARTIFACTS_DIR / "train.csv")
        test_df = pd.read_csv(ARTIFACTS_DIR / "test.csv")

        # Check row dimensions
        assert X_train.shape[0] == len(train_df)
        assert X_test.shape[0] == len(test_df)
        assert y_train.shape[0] == len(train_df)
        assert y_test.shape[0] == len(test_df)

        # Check sequence length consistency
        assert X_train.shape[1] == X_test.shape[1]
        assert X_train.shape[1] >= 15  # L >= 15

        # Check label target range [0, 5]
        assert y_train.min() == 0 and y_train.max() == 5
        assert y_test.min() == 0 and y_test.max() == 5


class TestClassicalModels:
    """Verifies Tasks 3 & 4: SVM and Naive Bayes models and results."""

    def test_svm_model_and_results(self):
        svm_model_path = MODELS_DIR / "svm_model.pkl"
        svm_results_path = ARTIFACTS_DIR / "svm_results.json"
        svm_preds_path = ARTIFACTS_DIR / "svm_test_preds.npy"

        assert svm_model_path.exists(), f"Missing {svm_model_path}"
        assert svm_results_path.exists(), f"Missing {svm_results_path}"
        assert svm_preds_path.exists(), f"Missing {svm_preds_path}"

        svm = joblib.load(svm_model_path)
        with open(svm_results_path, "r", encoding="utf-8") as f:
            res = json.load(f)

        assert res["accuracy"] >= 0.85, f"SVM accuracy {res['accuracy']} below expected baseline"
        assert res["macro_f1"] >= 0.85, f"SVM macro_f1 {res['macro_f1']} below expected baseline"
        assert len(res["confusion_matrix"]) == 6
        assert len(res["confusion_matrix"][0]) == 6

        preds = np.load(svm_preds_path)
        y_test = np.load(ARTIFACTS_DIR / "y_test.npy")
        assert preds.shape == y_test.shape
        assert set(preds).issubset({0, 1, 2, 3, 4, 5})

    def test_naive_bayes_model_and_results(self):
        nb_model_path = MODELS_DIR / "nb_model.pkl"
        nb_results_path = ARTIFACTS_DIR / "nb_results.json"
        nb_preds_path = ARTIFACTS_DIR / "nb_test_preds.npy"

        assert nb_model_path.exists(), f"Missing {nb_model_path}"
        assert nb_results_path.exists(), f"Missing {nb_results_path}"
        assert nb_preds_path.exists(), f"Missing {nb_preds_path}"

        nb = joblib.load(nb_model_path)
        with open(nb_results_path, "r", encoding="utf-8") as f:
            res = json.load(f)

        assert res["accuracy"] >= 0.85, f"NB accuracy {res['accuracy']} below expected baseline"
        assert res["macro_f1"] >= 0.85, f"NB macro_f1 {res['macro_f1']} below expected baseline"
        assert len(res["confusion_matrix"]) == 6
        assert len(res["confusion_matrix"][0]) == 6

        preds = np.load(nb_preds_path)
        y_test = np.load(ARTIFACTS_DIR / "y_test.npy")
        assert preds.shape == y_test.shape
        assert set(preds).issubset({0, 1, 2, 3, 4, 5})
