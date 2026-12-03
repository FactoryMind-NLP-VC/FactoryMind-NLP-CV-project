"""Tests for CV preprocessing (LAB-CLAHE, EXIF, NN mask resize) and train-only augmentations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from backend.cv.augment import (
    AugmentConfig,
    get_classifier_eval_transforms,
    get_classifier_train_transforms,
    get_patchcore_transforms,
)
from backend.cv.preprocess import (
    ImagePreprocessor,
    PreprocessConfig,
    extract_exif_metadata,
)


def test_preprocessor_clahe_roi_and_nearest_mask(tmp_path: Path):
    # Create synthetic BGR-like numpy image + binary mask
    img_arr = np.zeros((320, 320, 3), dtype=np.uint8)
    img_arr[40:280, 40:280] = [50, 120, 200]
    mask = np.zeros((320, 320), dtype=np.uint8)
    mask[100:220, 100:220] = 1

    img_path = tmp_path / "sample.jpg"
    Image.fromarray(img_arr).save(img_path)

    cfg = PreprocessConfig(
        resize_size=256,
        crop_size=224,
        use_clahe=True,
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=(8, 8),
        use_bilateral_denoise=True,
        roi=(20, 20, 300, 300),
    )
    prep = ImagePreprocessor(cfg)
    out = prep.process_file(img_path, mask=mask, return_tensor=True, crop=True)

    assert isinstance(out["image"], torch.Tensor)
    assert tuple(out["image"].shape) == (3, 224, 224)
    assert tuple(out["rgb_preview"].shape) == (224, 224, 3)
    assert tuple(out["mask"].shape) == (224, 224)
    # Nearest-neighbor resizing strictly preserves binary values {0, 1}
    assert set(np.unique(out["mask"]).tolist()).issubset({0, 1})
    assert "exif" in out
    meta = extract_exif_metadata(img_path)
    assert meta["exif_present"] is False


def test_augmentations_orientation_guard_and_patchcore_clean():
    tf_default = get_classifier_train_transforms(AugmentConfig(orientation_sensitive=False))
    tf_oriented = get_classifier_train_transforms(AugmentConfig(orientation_sensitive=True))
    tf_eval = get_classifier_eval_transforms()
    tf_pc = get_patchcore_transforms()

    default_types = [type(t) for t in tf_default.transforms]
    oriented_types = [type(t) for t in tf_oriented.transforms]
    pc_types = [type(t) for t in tf_pc.transforms]

    assert transforms.RandomHorizontalFlip in default_types
    assert transforms.RandomHorizontalFlip not in oriented_types
    assert transforms.RandomErasing in default_types
    assert transforms.GaussianBlur in default_types

    # PatchCore must only resize + center-crop + tensor/normalize
    assert transforms.RandomRotation not in pc_types
    assert transforms.ColorJitter not in pc_types
    assert transforms.RandomHorizontalFlip not in pc_types
    assert transforms.CenterCrop in pc_types

    dummy = Image.new("RGB", (256, 256), color=(128, 128, 128))
    assert tuple(tf_default(dummy).shape) == (3, 224, 224)
    assert tuple(tf_eval(dummy).shape) == (3, 224, 224)
    assert tuple(tf_pc(dummy).shape) == (3, 224, 224)
