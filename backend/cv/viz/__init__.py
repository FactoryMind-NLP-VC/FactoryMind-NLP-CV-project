"""Visualization utilities: heatmaps, Grad-CAM, ROC/PR curves, confusion matrices, UMAP/t-SNE & error galleries."""

from backend.cv.viz.embeddings import compute_2d_embedding, plot_embeddings_2d
from backend.cv.viz.gradcam import EfficientNetGradCAM, overlay_cam_on_rgb
from backend.cv.viz.plots import (
    overlay_anomaly_heatmap,
    plot_confusion_matrix,
    plot_error_gallery,
    plot_pixel_localization_panel,
    plot_roc_pr_curves,
)

__all__ = [
    "EfficientNetGradCAM",
    "compute_2d_embedding",
    "overlay_anomaly_heatmap",
    "overlay_cam_on_rgb",
    "plot_confusion_matrix",
    "plot_embeddings_2d",
    "plot_error_gallery",
    "plot_pixel_localization_panel",
    "plot_roc_pr_curves",
]
