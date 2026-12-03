"""Evaluation metrics for FactoryMind CV: Image/Pixel AUROC, PR-AUC, Pixel PRO, Macro-F1, Recall@FPR, and CPU latency."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def compute_image_anomaly_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Dict[str, Any]:
    """Compute image-level AUROC and PR-AUC (Average Precision)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        raise ValueError("Need both normal (0) and anomaly (1) samples to compute AUROC/PR-AUC.")

    auroc = float(roc_auc_score(yt, ys))
    pr_auc = float(average_precision_score(yt, ys))
    fpr, tpr, roc_thr = roc_curve(yt, ys)
    precision, recall, pr_thr = precision_recall_curve(yt, ys)
    return {
        "image_auroc": auroc,
        "image_pr_auc": pr_auc,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "roc_thresholds": roc_thr.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "pr_thresholds": pr_thr.tolist(),
    }


def compute_pixel_auroc(
    gt_masks: np.ndarray,
    pred_maps: np.ndarray,
) -> float:
    """Compute pixel-level AUROC across a stack of ground-truth masks (N, H, W) and anomaly maps (N, H, W)."""
    masks = (np.asarray(gt_masks) > 0).astype(np.int64).ravel()
    maps = np.asarray(pred_maps, dtype=np.float64).ravel()
    if len(np.unique(masks)) < 2:
        raise ValueError("Pixel masks must contain both background (0) and defect (1) pixels.")
    return float(roc_auc_score(masks, maps))


def compute_pixel_pro(
    gt_masks: np.ndarray,
    pred_maps: np.ndarray,
    max_fpr: float = 0.30,
    num_thresholds: int = 100,
) -> float:
    """Compute Per-Region Overlap (AUPRO) integrated up to ``max_fpr`` and normalized to [0, 1]."""
    masks = (np.asarray(gt_masks) > 0).astype(np.uint8)
    maps = np.asarray(pred_maps, dtype=np.float64)
    if masks.shape != maps.shape:
        raise ValueError(f"gt_masks shape {masks.shape} != pred_maps shape {maps.shape}")

    # Collect connected components for each positive mask
    regions: List[Tuple[int, np.ndarray]] = []
    for idx in range(masks.shape[0]):
        if masks[idx].max() == 0:
            continue
        num_labels, comp_map = cv2.connectedComponents(masks[idx])
        for label_id in range(1, num_labels):
            comp_mask = comp_map == label_id
            if np.any(comp_mask):
                regions.append((idx, comp_mask))

    if not regions:
        raise ValueError("Cannot compute Pixel PRO without any positive ground-truth defect regions.")

    bg_mask = masks == 0
    total_bg = int(np.sum(bg_mask))
    if total_bg == 0:
        raise ValueError("Cannot compute Pixel PRO when zero background pixels exist.")

    lo = float(np.min(maps))
    hi = float(np.max(maps))
    if np.isclose(lo, hi):
        return 0.0

    thresholds = np.linspace(lo, hi, num_thresholds)
    fprs: List[float] = []
    pros: List[float] = []

    for thr in thresholds:
        binary_preds = maps >= thr
        fp = int(np.sum(binary_preds & bg_mask))
        fpr = fp / total_bg

        overlaps = []
        for img_idx, comp_mask in regions:
            inter = int(np.sum(binary_preds[img_idx] & comp_mask))
            area = int(np.sum(comp_mask))
            overlaps.append(inter / area)
        mean_pro = float(np.mean(overlaps))
        fprs.append(fpr)
        pros.append(mean_pro)

    fprs_arr = np.asarray(fprs, dtype=np.float64)
    pros_arr = np.asarray(pros, dtype=np.float64)
    order = np.argsort(fprs_arr)
    fprs_sorted = fprs_arr[order]
    pros_sorted = pros_arr[order]

    # Restrict curve to [0, max_fpr] and interpolate endpoint at max_fpr
    mask_valid = fprs_sorted <= max_fpr
    x_pts = fprs_sorted[mask_valid]
    y_pts = pros_sorted[mask_valid]
    if x_pts.size == 0:
        return 0.0
    if x_pts[0] > 0.0:
        y0 = float(np.interp(0.0, fprs_sorted, pros_sorted))
        x_pts = np.insert(x_pts, 0, 0.0)
        y_pts = np.insert(y_pts, 0, y0)
    if x_pts[-1] < max_fpr:
        y_end = float(np.interp(max_fpr, fprs_sorted, pros_sorted))
        x_pts = np.append(x_pts, max_fpr)
        y_pts = np.append(y_pts, y_end)

    aupro = float(auc(x_pts, y_pts) / max_fpr)
    return float(np.clip(aupro, 0.0, 1.0))


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
    target_macro_f1: float = 0.80,
) -> Dict[str, Any]:
    """Compute Macro-F1 (checked against target >= 0.80), per-class P/R/F1, and confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    labels = list(range(len(class_names))) if class_names is not None else sorted(set(yt.tolist()) | set(yp.tolist()))
    names = list(class_names) if class_names is not None else [str(i) for i in labels]

    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(yt, yp, labels=labels)
    report = classification_report(
        yt,
        yp,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in names
    }
    return {
        "macro_f1": macro_f1,
        "target_macro_f1": float(target_macro_f1),
        "meets_target_macro_f1": bool(macro_f1 >= target_macro_f1),
        "accuracy": float(report["accuracy"]),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": names,
    }


def compute_per_class_recall_at_fpr(
    y_true: Sequence[int],
    anomaly_scores: Sequence[float],
    class_names: Optional[Sequence[str]] = None,
    normal_class_idx: int = 0,
    target_fpr: float = 0.05,
) -> Dict[str, Any]:
    """Compute per-defect-class recall at a fixed normal false-alarm rate (e.g., FPR = 5%).

    Uses the (1 - target_fpr) quantile of ``anomaly_scores`` on ``normal_class_idx`` samples
    as the operating threshold, then computes recall for every defect class at that threshold.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(anomaly_scores, dtype=np.float64)

    normal_mask = yt == normal_class_idx
    if not np.any(normal_mask):
        raise ValueError("No normal samples available to fix false-alarm rate.")

    normal_scores = scores[normal_mask]
    threshold = float(np.quantile(normal_scores, 1.0 - target_fpr))
    actual_fpr = float(np.mean(normal_scores >= threshold))

    unique_classes = sorted(set(yt.tolist()))
    per_class_recall: Dict[str, float] = {}
    for cls_idx in unique_classes:
        if cls_idx == normal_class_idx:
            continue
        cls_name = (
            class_names[cls_idx]
            if class_names is not None and cls_idx < len(class_names)
            else f"class_{cls_idx}"
        )
        cls_mask = yt == cls_idx
        per_class_recall[cls_name] = float(np.mean(scores[cls_mask] >= threshold))

    return {
        "target_fpr": float(target_fpr),
        "actual_fpr": actual_fpr,
        "threshold": threshold,
        "per_class_recall": per_class_recall,
    }


def benchmark_cpu_latency(
    predict_fn: Callable[[Any], Any],
    sample_input: Any,
    warmup_runs: int = 3,
    timed_runs: int = 20,
) -> Dict[str, float]:
    """Measure single-image or batch CPU inference latency (ms)."""
    for _ in range(max(0, warmup_runs)):
        _ = predict_fn(sample_input)

    latencies_ms: List[float] = []
    for _ in range(max(1, timed_runs)):
        t0 = time.perf_counter()
        _ = predict_fn(sample_input)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "throughput_fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }
