"""Visualization suite: pixel heatmaps, ROC/PR curves, confusion matrices, and error galleries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from backend.cv.viz.gradcam import overlay_cam_on_rgb


def overlay_anomaly_heatmap(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay pixel anomaly map onto RGB image using JET colormap."""
    return overlay_cam_on_rgb(image_rgb, anomaly_map, alpha=alpha)


def plot_pixel_localization_panel(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    title: str = "Defect Localization",
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Create side-by-side Original, Anomaly Heatmap, Overlay (and optional GT Mask) panel."""
    overlay = overlay_anomaly_heatmap(image_rgb, anomaly_map, alpha=0.45)
    cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4), dpi=150)

    axes[0].imshow(image_rgb)
    axes[0].set_title("Input RGB")
    axes[0].axis("off")

    im = axes[1].imshow(anomaly_map, cmap="jet")
    axes[1].set_title("Anomaly Heatmap")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    if gt_mask is not None:
        axes[3].imshow(gt_mask, cmap="gray")
        axes[3].set_title("Ground Truth Mask")
        axes[3].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_roc_pr_curves(
    curves: Dict[str, Dict[str, Any]],
    output_path: Optional[str | Path] = None,
    title: str = "Anomaly Detection ROC & PR Curves",
) -> plt.Figure:
    """Plot ROC and Precision-Recall curves for one or more models."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    for model_name, res in curves.items():
        ax_roc.plot(
            res["fpr"],
            res["tpr"],
            linewidth=2,
            label=f"{model_name} (AUROC={res['image_auroc']:.3f})",
        )
        ax_pr.plot(
            res["recall"],
            res["precision"],
            linewidth=2,
            label=f"{model_name} (PR-AUC={res['image_pr_auc']:.3f})",
        )

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_roc.grid(True, linestyle="--", alpha=0.3)

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.legend(fontsize=8, loc="lower left")
    ax_pr.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray | Sequence[Sequence[int]],
    class_names: Sequence[str],
    normalize: bool = True,
    output_path: Optional[str | Path] = None,
    title: str = "Defect Classification Confusion Matrix",
) -> plt.Figure:
    """Plot annotated confusion matrix heatmap."""
    mat = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        display_mat = mat / row_sums
        fmt = ".2f"
    else:
        display_mat = mat
        fmt = ".0f"

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    sns.heatmap(
        display_mat,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_error_gallery(
    images_rgb: Sequence[np.ndarray],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    scores: Optional[Sequence[float]] = None,
    max_items: int = 12,
    cols: int = 4,
    output_path: Optional[str | Path] = None,
    title: str = "Misclassification & Error Gallery",
) -> plt.Figure:
    """Render a grid gallery of misclassified / high-error inspection images."""
    error_indices = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]
    selected = error_indices[:max_items] if error_indices else list(range(min(len(images_rgb), max_items)))

    n = max(1, len(selected))
    n_cols = min(cols, n)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.6 * n_rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for plot_i, idx in enumerate(selected):
        ax = axes_flat[plot_i]
        ax.imshow(images_rgb[idx])
        score_str = f"\nscore={scores[idx]:.3f}" if scores is not None else ""
        color = "red" if y_true[idx] != y_pred[idx] else "green"
        ax.set_title(f"T: {y_true[idx]}\nP: {y_pred[idx]}{score_str}", fontsize=8.5, color=color)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig
