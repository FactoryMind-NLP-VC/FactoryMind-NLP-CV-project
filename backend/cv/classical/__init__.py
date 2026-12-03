"""Classical computer vision baselines: Color/Texture Histograms + HOG with SVM & Isolation Forest."""

from backend.cv.classical.baseline import (
    ClassicalAnomalyDetector,
    ClassicalDefectClassifier,
    ClassicalFeatureConfig,
    extract_classical_features,
)

__all__ = [
    "ClassicalAnomalyDetector",
    "ClassicalDefectClassifier",
    "ClassicalFeatureConfig",
    "extract_classical_features",
]
