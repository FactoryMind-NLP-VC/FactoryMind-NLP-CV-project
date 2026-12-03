"""Train-only augmentation pipelines for Supervised Classifier and PatchCore."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from torchvision import transforms

from backend.cv.config import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class AugmentConfig:
    resize_size: int = 256
    crop_size: int = 224
    rotation_degrees: float = 15.0
    horizontal_flip_prob: float = 0.5
    orientation_sensitive: bool = False  # True omits horizontal flip when orientation defines defect
    color_brightness: float = 0.2
    color_contrast: float = 0.2
    color_saturation: float = 0.1
    gaussian_blur_kernel: int = 5
    gaussian_blur_sigma: tuple[float, float] = (0.1, 2.0)
    random_erasing_prob: float = 0.3


def get_classifier_train_transforms(
    config: Optional[AugmentConfig] = None,
    enable_augmentations: bool = True,
) -> transforms.Compose:
    """Supervised classifier train-only transform pipeline.

    Applies RandomCrop(224), RandomRotation(15), optional RandomHorizontalFlip(0.5)
    (omitted when ``orientation_sensitive=True``), ColorJitter(0.2, 0.2, 0.1),
    GaussianBlur(5, (0.1, 2.0)), ImageNet normalization, and RandomErasing(p=0.3).
    """
    cfg = config or AugmentConfig()
    if not enable_augmentations:
        return get_classifier_eval_transforms(resize_size=cfg.resize_size, crop_size=cfg.crop_size)

    ops = [
        transforms.Resize((cfg.resize_size, cfg.resize_size)),
        transforms.RandomCrop(cfg.crop_size),
        transforms.RandomRotation(degrees=cfg.rotation_degrees),
    ]
    if not cfg.orientation_sensitive and cfg.horizontal_flip_prob > 0.0:
        ops.append(transforms.RandomHorizontalFlip(p=cfg.horizontal_flip_prob))

    ops.extend(
        [
            transforms.ColorJitter(
                brightness=cfg.color_brightness,
                contrast=cfg.color_contrast,
                saturation=cfg.color_saturation,
            ),
            transforms.GaussianBlur(
                kernel_size=cfg.gaussian_blur_kernel,
                sigma=cfg.gaussian_blur_sigma,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=cfg.random_erasing_prob),
        ]
    )
    return transforms.Compose(ops)


def get_classifier_eval_transforms(
    resize_size: int = 256,
    crop_size: int = 224,
) -> transforms.Compose:
    """Deterministic validation/test transforms for supervised classifier."""
    return transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_patchcore_transforms(
    resize_size: int = 256,
    crop_size: int = 224,
) -> transforms.Compose:
    """PatchCore transform pipeline: resize and center-crop only (no geometric/color aug)."""
    return transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
