"""Track B: EfficientNet-B0 classifier builder and two-stage freeze/unfreeze helpers (timm)."""

from __future__ import annotations

import warnings
from typing import Tuple

import torch.nn as nn


class _TorchvisionEfficientNetWrapper(nn.Module):
    """Fallback wrapper matching timm's `.blocks[-2:]` and `.classifier` interface when timm is absent."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision import models
        from torchvision.models import EfficientNet_B0_Weights

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            base = models.efficientnet_b0(weights=weights)
        except Exception:
            base = models.efficientnet_b0(weights=None)

        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_features, num_classes)

        self.conv_stem = base.features[0]
        # features[1:8] correspond to the 7 MBConv stages (matching timm's 7 blocks)
        self.blocks = nn.Sequential(*list(base.features[1:8]))
        self.conv_head = base.features[8]
        self.avgpool = base.avgpool
        self.classifier = base.classifier

    def forward_features(self, x):
        x = self.conv_stem(x)
        x = self.blocks(x)
        x = self.conv_head(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)


def build_efficientnet_b0(
    num_classes: int,
    pretrained: bool = True,
) -> Tuple[nn.Module, str]:
    """Build EfficientNet-B0 via `timm` (with clean torchvision fallback if timm is unavailable)."""
    try:
        import timm  # type: ignore

        try:
            model = timm.create_model(
                "efficientnet_b0",
                pretrained=pretrained,
                num_classes=num_classes,
            )
            return model, "timm"
        except Exception:
            model = timm.create_model(
                "efficientnet_b0",
                pretrained=False,
                num_classes=num_classes,
            )
            return model, "timm"
    except ImportError:
        warnings.warn(
            "timm is not installed; falling back to torchvision efficientnet_b0 wrapper. "
            "Install timm (`pip install timm`) for native timm weights.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _TorchvisionEfficientNetWrapper(num_classes=num_classes, pretrained=pretrained), "torchvision_fallback"


def _set_head_trainable(model: nn.Module, trainable: bool = True) -> None:
    if hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad_(trainable)
    elif hasattr(model, "get_classifier"):
        head = model.get_classifier()
        if isinstance(head, nn.Module):
            for p in head.parameters():
                p.requires_grad_(trainable)


def freeze_backbone_for_stage1(model: nn.Module) -> int:
    """Stage 1: freeze entire backbone and leave only classifier head trainable."""
    for param in model.parameters():
        param.requires_grad_(False)
    _set_head_trainable(model, True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def unfreeze_last_two_blocks_for_stage2(model: nn.Module) -> int:
    """Stage 2: unfreeze `model.blocks[-2:]` (plus conv_head/bn2/classifier) for fine-tuning."""
    for param in model.parameters():
        param.requires_grad_(False)

    if hasattr(model, "blocks"):
        for block in model.blocks[-2:]:
            for param in block.parameters():
                param.requires_grad_(True)

    for attr in ("conv_head", "bn2"):
        if hasattr(model, attr):
            mod = getattr(model, attr)
            if isinstance(mod, nn.Module):
                for param in mod.parameters():
                    param.requires_grad_(True)

    _set_head_trainable(model, True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_target_gradcam_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional layer suitable for Grad-CAM on EfficientNet-B0."""
    if hasattr(model, "conv_head") and isinstance(model.conv_head, nn.Module):
        return model.conv_head
    if hasattr(model, "blocks"):
        return model.blocks[-1]
    raise AttributeError("Unable to locate convolutional target layer on EfficientNet-B0 model.")
