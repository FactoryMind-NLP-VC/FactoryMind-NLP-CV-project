"""Track A: PatchCore Unsupervised Anomaly Detection & Localization using WideResNet50."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import Wide_ResNet50_2_Weights


@dataclass
class PatchCoreConfig:
    pretrained: bool = True
    coreset_ratio: float = 0.10  # 1% to 10% coreset subsampling
    coreset_proj_dim: int = 128
    neighborhood_kernel: int = 3
    gaussian_sigma: float = 4.0
    input_size: int = 224
    seed: int = 42
    device: str = "cpu"


@dataclass
class PatchCorePrediction:
    image_score: float
    anomaly_map: np.ndarray  # (H, W) float32
    is_anomalous: bool
    threshold: float


def greedy_coreset_subsample(
    embeddings: torch.Tensor,
    coreset_ratio: float,
    proj_dim: int = 128,
    seed: int = 42,
    max_candidates: int = 40000,
    max_coreset: int = 4000,
) -> torch.Tensor:
    """Greedy k-center coreset subsampling into a compact memory bank (1%-10% default)."""
    if not (0.0 < coreset_ratio <= 1.0):
        raise ValueError(f"coreset_ratio must be in (0, 1], got {coreset_ratio}")

    n_total = embeddings.shape[0]
    if n_total == 0:
        raise ValueError("Cannot build PatchCore memory bank from zero patch embeddings.")

    rng = np.random.default_rng(seed)
    if n_total > max_candidates:
        keep_idx = torch.from_numpy(rng.choice(n_total, size=max_candidates, replace=False)).long()
        embeddings = embeddings[keep_idx]
        n_total = max_candidates

    n_select = min(max_coreset, max(1, int(round(n_total * coreset_ratio))))
    if n_select >= n_total:
        return embeddings.clone()
    feat_dim = embeddings.shape[1]

    # Johnson-Lindenstrauss projection accelerates greedy k-center distance updates on CPU
    if proj_dim and feat_dim > proj_dim:
        g = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn(feat_dim, proj_dim, generator=g, dtype=embeddings.dtype) / np.sqrt(proj_dim)
        projected = embeddings @ proj
    else:
        projected = embeddings

    start_idx = int(rng.integers(0, n_total))
    selected_indices: List[int] = [start_idx]

    min_dists = torch.cdist(projected, projected[start_idx : start_idx + 1], p=2).squeeze(1)

    for _ in range(1, n_select):
        next_idx = int(torch.argmax(min_dists).item())
        selected_indices.append(next_idx)
        new_dists = torch.cdist(projected, projected[next_idx : next_idx + 1], p=2).squeeze(1)
        min_dists = torch.minimum(min_dists, new_dists)

    idx_tensor = torch.tensor(selected_indices, dtype=torch.long)
    return embeddings[idx_tensor].clone()


def select_threshold_from_validation(
    val_scores: Sequence[float],
    val_labels: Optional[Sequence[int]] = None,
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    """Select decision threshold strictly on validation scores (never touching test set).

    If ``val_labels`` contains both normal (0) and anomaly (1) samples, picks the threshold
    maximizing validation F1. If only normal samples exist in validation, uses the
    (1 - target_fpr) empirical quantile of normal validation scores.
    """
    scores = np.asarray(val_scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Validation scores cannot be empty.")

    if val_labels is not None:
        labels = np.asarray(val_labels, dtype=np.int64)
        uniq = set(labels.tolist())
        if 0 in uniq and 1 in uniq:
            candidates = np.unique(scores)
            best_f1 = -1.0
            best_thr = float(candidates[0])
            best_prec = 0.0
            best_rec = 0.0
            for thr in candidates:
                preds = (scores >= thr).astype(np.int64)
                tp = int(np.sum((preds == 1) & (labels == 1)))
                fp = int(np.sum((preds == 1) & (labels == 0)))
                fn = int(np.sum((preds == 0) & (labels == 1)))
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = float(thr)
                    best_prec = prec
                    best_rec = rec
            return {
                "threshold": best_thr,
                "val_f1": best_f1,
                "val_precision": best_prec,
                "val_recall": best_rec,
                "method": 1.0,  # 1.0 = val_max_f1
            }

    thr = float(np.quantile(scores, 1.0 - target_fpr))
    return {
        "threshold": thr,
        "val_f1": 0.0,
        "val_precision": 0.0,
        "val_recall": 0.0,
        "method": 0.0,  # 0.0 = normal_quantile
    }


class PatchCoreModel:
    """PatchCore anomaly detector using WideResNet50 layers 2 and 3 + coreset memory bank."""

    def __init__(self, config: Optional[PatchCoreConfig] = None) -> None:
        self.config = config or PatchCoreConfig()
        self.device = torch.device(self.config.device)
        self.backbone = self._load_backbone(pretrained=self.config.pretrained).to(self.device)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        self._features: Dict[str, torch.Tensor] = {}
        self._register_hooks()

        self.avg_pool = nn.AvgPool2d(
            kernel_size=self.config.neighborhood_kernel,
            stride=1,
            padding=self.config.neighborhood_kernel // 2,
        )
        self.memory_bank: Optional[torch.Tensor] = None
        self.threshold: float = 0.0
        self.spatial_shape: Tuple[int, int] = (28, 28)

    @staticmethod
    def _load_backbone(pretrained: bool) -> nn.Module:
        if not pretrained:
            return models.wide_resnet50_2(weights=None)
        try:
            return models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        except Exception:
            # Graceful fallback if offline without cached weights
            return models.wide_resnet50_2(weights=None)

    def _register_hooks(self) -> None:
        def _hook(name: str):
            def fn(_module, _inp, out):
                self._features[name] = out.detach()
            return fn

        self.backbone.layer2.register_forward_hook(_hook("layer2"))
        self.backbone.layer3.register_forward_hook(_hook("layer3"))

    @torch.no_grad()
    def extract_patch_embeddings(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Extract aligned local-neighborhood patch features from WideResNet50 layers 2 & 3.

        Returns:
            patch_embeddings: Tensor of shape (B, H_p * W_p, C_total) on CPU.
            spatial_shape: (H_p, W_p) patch grid dimensions.
        """
        self._features.clear()
        _ = self.backbone(images.to(self.device))

        f2 = self.avg_pool(self._features["layer2"])
        f3 = self.avg_pool(self._features["layer3"])

        # Upsample layer3 feature map to layer2 spatial dimensions (typically 28x28)
        f3_up = F.interpolate(
            f3, size=f2.shape[-2:], mode="bilinear", align_corners=False
        )
        fused = torch.cat([f2, f3_up], dim=1)  # (B, 1536, H_p, W_p)

        b, c, h_p, w_p = fused.shape
        self.spatial_shape = (h_p, w_p)
        patches = fused.permute(0, 2, 3, 1).reshape(b, h_p * w_p, c).cpu()
        return patches, (h_p, w_p)

    def fit(
        self,
        normal_dataloader: Any,
        coreset_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build coreset memory bank strictly from normal training images."""
        ratio = coreset_ratio if coreset_ratio is not None else self.config.coreset_ratio
        if not (0.01 <= ratio <= 0.10):
            raise ValueError(
                f"PatchCore coreset_ratio must be in [0.01, 0.10] (1%-10%), got {ratio}"
            )

        all_patches: List[torch.Tensor] = []
        n_images = 0
        for batch in normal_dataloader:
            imgs = batch["image"] if isinstance(batch, dict) else batch[0]
            if isinstance(batch, dict) and "is_anomaly" in batch:
                if int(torch.sum(batch["is_anomaly"]).item()) > 0:
                    raise AssertionError(
                        "PatchCore.fit received anomalous images! Training must use normal images only."
                    )
            patches, _ = self.extract_patch_embeddings(imgs)
            all_patches.append(patches.reshape(-1, patches.shape[-1]))
            n_images += int(imgs.shape[0])

        full_bank = torch.cat(all_patches, dim=0)
        self.memory_bank = greedy_coreset_subsample(
            full_bank,
            coreset_ratio=ratio,
            proj_dim=self.config.coreset_proj_dim,
            seed=self.config.seed,
        )
        return {
            "n_train_images": n_images,
            "total_patches": int(full_bank.shape[0]),
            "coreset_patches": int(self.memory_bank.shape[0]),
            "coreset_ratio": float(ratio),
            "embedding_dim": int(self.memory_bank.shape[1]),
        }

    def fit_from_tensors(
        self,
        normal_images: torch.Tensor,
        batch_size: int = 16,
        coreset_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Convenience fit method for in-memory normal image tensor (N, 3, 224, 224)."""
        batches = [
            (normal_images[i : i + batch_size],)
            for i in range(0, len(normal_images), batch_size)
        ]
        return self.fit(batches, coreset_ratio=coreset_ratio)

    def _nearest_neighbor_distances(
        self, patch_batch: torch.Tensor, chunk_size: int = 2048
    ) -> torch.Tensor:
        """Compute minimum Euclidean distance from each patch to memory bank."""
        if self.memory_bank is None:
            raise RuntimeError("PatchCore memory bank is empty. Call fit() or load() first.")

        bank = self.memory_bank
        b, n_patches, dim = patch_batch.shape
        flat = patch_batch.reshape(-1, dim)

        min_dists = []
        for start in range(0, flat.shape[0], chunk_size):
            sub = flat[start : start + chunk_size]
            dists = torch.cdist(sub, bank, p=2)
            nn_dist, _ = torch.min(dists, dim=1)
            min_dists.append(nn_dist)

        return torch.cat(min_dists, dim=0).reshape(b, n_patches)

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> List[PatchCorePrediction]:
        """Score a batch of preprocessed (B, 3, 224, 224) tensors."""
        patches, (h_p, w_p) = self.extract_patch_embeddings(images)
        patch_dists = self._nearest_neighbor_distances(patches)

        # Image score = max patch score
        image_scores = torch.max(patch_dists, dim=1).values.numpy()

        # Upsample patch distance grid to (input_size, input_size) & smooth
        maps_grid = patch_dists.reshape(-1, 1, h_p, w_p)
        upsampled = F.interpolate(
            maps_grid,
            size=(self.config.input_size, self.config.input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).numpy()

        preds: List[PatchCorePrediction] = []
        ksize = int(max(3, 2 * round(3 * self.config.gaussian_sigma) + 1))
        for idx in range(len(image_scores)):
            amap = upsampled[idx].astype(np.float32)
            if self.config.gaussian_sigma > 0:
                amap = cv2.GaussianBlur(amap, (ksize, ksize), sigmaX=self.config.gaussian_sigma)
            score = float(image_scores[idx])
            preds.append(
                PatchCorePrediction(
                    image_score=score,
                    anomaly_map=amap,
                    is_anomalous=(score >= self.threshold),
                    threshold=float(self.threshold),
                )
            )
        return preds

    def calibrate_threshold(
        self,
        val_dataloader: Any,
        target_fpr: float = 0.05,
    ) -> Dict[str, float]:
        """Select anomaly threshold strictly on validation data."""
        val_scores: List[float] = []
        val_labels: List[int] = []
        has_labels = False

        for batch in val_dataloader:
            imgs = batch["image"] if isinstance(batch, dict) else batch[0]
            batch_preds = self.predict_batch(imgs)
            val_scores.extend(p.image_score for p in batch_preds)
            if isinstance(batch, dict) and "is_anomaly" in batch:
                has_labels = True
                val_labels.extend(int(x) for x in batch["is_anomaly"].tolist())

        stats = select_threshold_from_validation(
            val_scores=val_scores,
            val_labels=val_labels if has_labels else None,
            target_fpr=target_fpr,
        )
        self.threshold = stats["threshold"]
        return stats

    def save(self, output_dir: str | Path) -> Path:
        """Persist memory bank, threshold, and PatchCore config."""
        if self.memory_bank is None:
            raise RuntimeError("Cannot save uninitialized PatchCore model.")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.memory_bank, out / "memory_bank.pt")
        meta = {
            "pretrained": bool(self.config.pretrained),
            "threshold": float(self.threshold),
            "spatial_shape": list(self.spatial_shape),
            "coreset_ratio": float(self.config.coreset_ratio),
            "coreset_proj_dim": int(self.config.coreset_proj_dim),
            "neighborhood_kernel": int(self.config.neighborhood_kernel),
            "gaussian_sigma": float(self.config.gaussian_sigma),
            "input_size": int(self.config.input_size),
            "seed": int(self.config.seed),
        }
        (out / "patchcore_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, model_dir: str | Path, pretrained: Optional[bool] = None, device: str = "cpu") -> "PatchCoreModel":
        """Load saved PatchCore memory bank and threshold."""
        src = Path(model_dir)
        meta = json.loads((src / "patchcore_meta.json").read_text(encoding="utf-8"))
        use_pretrained = bool(meta.get("pretrained", True)) if pretrained is None else bool(pretrained)
        cfg = PatchCoreConfig(
            pretrained=use_pretrained,
            coreset_ratio=meta["coreset_ratio"],
            coreset_proj_dim=meta["coreset_proj_dim"],
            neighborhood_kernel=meta["neighborhood_kernel"],
            gaussian_sigma=meta["gaussian_sigma"],
            input_size=meta["input_size"],
            seed=meta["seed"],
            device=device,
        )
        model = cls(config=cfg)
        model.memory_bank = torch.load(src / "memory_bank.pt", map_location="cpu", weights_only=True)
        model.threshold = float(meta["threshold"])
        model.spatial_shape = tuple(meta["spatial_shape"])
        return model
