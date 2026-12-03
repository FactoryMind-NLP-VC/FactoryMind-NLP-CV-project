"""Training entrypoint for Track A: PatchCore normal-only memory bank + validation threshold selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from torch.utils.data import DataLoader

from backend.cv.augment import get_patchcore_transforms
from backend.cv.config import set_seed
from backend.cv.datasets.base import CVImageDataset, CVSample
from backend.cv.patchcore.model import PatchCoreConfig, PatchCoreModel
from backend.cv.preprocess import ImagePreprocessor, PreprocessConfig


def train_patchcore(
    train_samples: Sequence[CVSample],
    val_samples: Optional[Sequence[CVSample]] = None,
    config: Optional[PatchCoreConfig] = None,
    preprocess_config: Optional[PreprocessConfig] = None,
    batch_size: int = 16,
    target_fpr: float = 0.05,
    save_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train PatchCore on normal images only and select threshold strictly on validation samples."""
    cfg = config or PatchCoreConfig()
    set_seed(cfg.seed)

    normal_train = [s for s in train_samples if not s.is_anomaly]
    if not normal_train:
        raise ValueError("No normal images found in train_samples for PatchCore.")

    prep = ImagePreprocessor(preprocess_config or PreprocessConfig())
    tf = get_patchcore_transforms(
        resize_size=prep.config.resize_size,
        crop_size=prep.config.crop_size,
    )

    train_ds = CVImageDataset(normal_train, preprocessor=prep, transform=tf, return_mask=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = PatchCoreModel(config=cfg)
    fit_stats = model.fit(train_loader, coreset_ratio=cfg.coreset_ratio)

    val_stats: Dict[str, float] = {}
    if val_samples:
        val_ds = CVImageDataset(val_samples, preprocessor=prep, transform=tf, return_mask=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        val_stats = model.calibrate_threshold(val_loader, target_fpr=target_fpr)
    else:
        # Fallback: calibrate normal quantile on train normal scores if no val split provided
        val_stats = model.calibrate_threshold(train_loader, target_fpr=target_fpr)

    saved_path: Optional[str] = None
    if save_dir is not None:
        saved_path = str(model.save(save_dir))

    return {
        "model": model,
        "fit_stats": fit_stats,
        "val_stats": val_stats,
        "saved_dir": saved_path,
    }
