"""Color/texture histograms + HOG feature extractor paired with SVM or Isolation Forest."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class ClassicalFeatureConfig:
    color_bins: int = 16
    lbp_bins: int = 16
    hog_win_size: Tuple[int, int] = (64, 64)
    hog_block_size: Tuple[int, int] = (16, 16)
    hog_block_stride: Tuple[int, int] = (8, 8)
    hog_cell_size: Tuple[int, int] = (8, 8)
    hog_nbins: int = 9


def _compute_lbp_histogram(gray: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Compute a fast 8-neighbor Local Binary Pattern (LBP) texture histogram in pure NumPy."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return np.zeros(n_bins, dtype=np.float32)

    center = gray[1:-1, 1:-1]
    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)

    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, 256))
    hist = hist.astype(np.float32)
    denom = hist.sum() + 1e-6
    return hist / denom


def _compute_gradient_texture_hist(gray: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Compute Sobel edge magnitude histogram as complementary texture descriptor."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    hist, _ = np.histogram(mag.ravel(), bins=n_bins, range=(0.0, 255.0))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def _compute_hog_features(gray: np.ndarray, cfg: ClassicalFeatureConfig) -> np.ndarray:
    """Compute HOG descriptor using skimage, OpenCV HOGDescriptor, or pure-NumPy Dalal-Triggs HOG."""
    gray_hog = cv2.resize(gray, cfg.hog_win_size, interpolation=cv2.INTER_AREA)

    try:
        from skimage.feature import hog as skimage_hog  # type: ignore

        vec = skimage_hog(
            gray_hog,
            orientations=cfg.hog_nbins,
            pixels_per_cell=cfg.hog_cell_size,
            cells_per_block=(
                cfg.hog_block_size[0] // cfg.hog_cell_size[0],
                cfg.hog_block_size[1] // cfg.hog_cell_size[1],
            ),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        return np.asarray(vec, dtype=np.float32)
    except ImportError:
        pass

    hog_cls = getattr(cv2, "HOGDescriptor", None)
    if hog_cls is None and hasattr(cv2, "objdetect"):
        hog_cls = getattr(cv2.objdetect, "HOGDescriptor", None)
    if hog_cls is not None:
        hog = hog_cls(
            cfg.hog_win_size,
            cfg.hog_block_size,
            cfg.hog_block_stride,
            cfg.hog_cell_size,
            cfg.hog_nbins,
        )
        return hog.compute(gray_hog).flatten().astype(np.float32)

    # Pure-NumPy Dalal-Triggs unsigned HOG (0-180 deg) with 2x2 block L2 normalization
    gx = cv2.Sobel(gray_hog.astype(np.float32), cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray_hog.astype(np.float32), cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)

    cell_h, cell_w = cfg.hog_cell_size
    n_cells_y = cfg.hog_win_size[1] // cell_h
    n_cells_x = cfg.hog_win_size[0] // cell_w
    bin_width = 180.0 / cfg.hog_nbins

    cell_hist = np.zeros((n_cells_y, n_cells_x, cfg.hog_nbins), dtype=np.float32)
    bin_idx = np.clip((ang / bin_width).astype(np.int32), 0, cfg.hog_nbins - 1)
    for cy in range(n_cells_y):
        y0, y1 = cy * cell_h, (cy + 1) * cell_h
        for cx in range(n_cells_x):
            x0, x1 = cx * cell_w, (cx + 1) * cell_w
            np.add.at(cell_hist[cy, cx], bin_idx[y0:y1, x0:x1].ravel(), mag[y0:y1, x0:x1].ravel())

    by = max(1, cfg.hog_block_size[1] // cell_h)
    bx = max(1, cfg.hog_block_size[0] // cell_w)
    sy = max(1, cfg.hog_block_stride[1] // cell_h)
    sx = max(1, cfg.hog_block_stride[0] // cell_w)

    blocks = []
    for y in range(0, n_cells_y - by + 1, sy):
        for x in range(0, n_cells_x - bx + 1, sx):
            blk = cell_hist[y : y + by, x : x + bx].ravel()
            norm = float(np.sqrt(np.sum(blk * blk) + 1e-6))
            blocks.append(blk / norm)
    return np.concatenate(blocks).astype(np.float32) if blocks else cell_hist.ravel()


def extract_classical_features(
    image_rgb: np.ndarray,
    config: Optional[ClassicalFeatureConfig] = None,
) -> np.ndarray:
    """Extract concatenated RGB/HSV color histograms, LBP/gradient texture histograms, and HOG vector."""
    cfg = config or ClassicalFeatureConfig()
    if image_rgb.dtype != np.uint8:
        img = np.clip(image_rgb, 0, 255).astype(np.uint8)
    else:
        img = image_rgb

    # 1. Color histograms (RGB + HSV)
    color_feats: List[np.ndarray] = []
    for ch in range(3):
        h = cv2.calcHist([img], [ch], None, [cfg.color_bins], [0, 256]).flatten()
        color_feats.append(h / (h.sum() + 1e-6))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv_ranges = [(0, 180), (0, 256), (0, 256)]
    for ch, (lo, hi) in enumerate(hsv_ranges):
        h = cv2.calcHist([hsv], [ch], None, [cfg.color_bins], [lo, hi]).flatten()
        color_feats.append(h / (h.sum() + 1e-6))

    # 2. Texture histograms (LBP + Sobel gradient magnitude)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp_hist = _compute_lbp_histogram(gray, n_bins=cfg.lbp_bins)
    grad_hist = _compute_gradient_texture_hist(gray, n_bins=cfg.lbp_bins)

    # 3. HOG descriptor
    hog_vec = _compute_hog_features(gray, cfg)

    return np.concatenate(color_feats + [lbp_hist, grad_hist, hog_vec]).astype(np.float32)


def extract_batch_features(
    images_rgb: Sequence[np.ndarray],
    config: Optional[ClassicalFeatureConfig] = None,
) -> np.ndarray:
    return np.vstack([extract_classical_features(img, config=config) for img in images_rgb])


class ClassicalDefectClassifier:
    """Supervised classical baseline: Color/Texture/HOG features + RBF/Linear SVM."""

    def __init__(
        self,
        feature_config: Optional[ClassicalFeatureConfig] = None,
        c: float = 1.0,
        kernel: str = "rbf",
        seed: int = 42,
    ) -> None:
        self.feature_config = feature_config or ClassicalFeatureConfig()
        self.scaler = StandardScaler()
        self.svm = SVC(
            C=c,
            kernel=kernel,
            probability=True,
            class_weight="balanced",
            random_state=seed,
        )
        self.classes_: List[str] = []

    def fit(
        self,
        images_rgb: Sequence[np.ndarray],
        labels: Sequence[int],
        class_names: Optional[Sequence[str]] = None,
    ) -> "ClassicalDefectClassifier":
        x = extract_batch_features(images_rgb, self.feature_config)
        x_scaled = self.scaler.fit_transform(x)
        self.svm.fit(x_scaled, np.asarray(labels))
        if class_names is not None:
            self.classes_ = list(class_names)
        else:
            self.classes_ = [str(c) for c in self.svm.classes_]
        return self

    def predict_proba(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        x = extract_batch_features(images_rgb, self.feature_config)
        x_scaled = self.scaler.transform(x)
        return self.svm.predict_proba(x_scaled)

    def predict(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        x = extract_batch_features(images_rgb, self.feature_config)
        x_scaled = self.scaler.transform(x)
        return self.svm.predict(x_scaled)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as f:
            pickle.dump(self, f)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ClassicalDefectClassifier":
        with Path(path).open("rb") as f:
            return pickle.load(f)


class ClassicalAnomalyDetector:
    """Unsupervised classical baseline: Color/Texture/HOG features + Isolation Forest (normal-only)."""

    def __init__(
        self,
        feature_config: Optional[ClassicalFeatureConfig] = None,
        contamination: float = 0.05,
        n_estimators: int = 200,
        seed: int = 42,
    ) -> None:
        self.feature_config = feature_config or ClassicalFeatureConfig()
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=seed,
        )
        self.threshold: float = 0.0

    def fit(self, normal_images_rgb: Sequence[np.ndarray]) -> "ClassicalAnomalyDetector":
        x = extract_batch_features(normal_images_rgb, self.feature_config)
        x_scaled = self.scaler.fit_transform(x)
        self.iforest.fit(x_scaled)
        # Positive score => higher means more anomalous
        self.threshold = 0.0
        return self

    def score_samples(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        x = extract_batch_features(images_rgb, self.feature_config)
        x_scaled = self.scaler.transform(x)
        return -self.iforest.decision_function(x_scaled)

    def predict(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        scores = self.score_samples(images_rgb)
        return (scores >= self.threshold).astype(np.int64)
