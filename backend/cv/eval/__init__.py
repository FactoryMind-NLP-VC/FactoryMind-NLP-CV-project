"""Evaluation metrics and ablation suite for FactoryMind CV."""

from backend.cv.eval.ablations import (
    AblationResult,
    export_ablation_report,
    run_classifier_ablation_suite,
    run_patchcore_coreset_ablation,
)
from backend.cv.eval.metrics import (
    benchmark_cpu_latency,
    compute_classification_metrics,
    compute_image_anomaly_metrics,
    compute_per_class_recall_at_fpr,
    compute_pixel_auroc,
    compute_pixel_pro,
)

__all__ = [
    "AblationResult",
    "benchmark_cpu_latency",
    "compute_classification_metrics",
    "compute_image_anomaly_metrics",
    "compute_per_class_recall_at_fpr",
    "compute_pixel_auroc",
    "compute_pixel_pro",
    "export_ablation_report",
    "run_classifier_ablation_suite",
    "run_patchcore_coreset_ablation",
]
