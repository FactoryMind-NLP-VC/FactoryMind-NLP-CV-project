"""Grad-CAM localization maps for EfficientNet-B0 defect classifier."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.cv.classifier.model import get_target_gradcam_layer


class EfficientNetGradCAM:
    """Lightweight hook-based Grad-CAM requiring no external grad-cam dependency."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or get_target_gradcam_layer(model)
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, out) -> None:
        self._activations = out.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "EfficientNetGradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap for a single (1, 3, H, W) image tensor."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_cls = int(torch.argmax(probs, dim=1).item())
        cls_idx = pred_cls if target_class is None else int(target_class)
        confidence = float(probs[0, cls_idx].item())

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)

        lo, hi = float(cam_np.min()), float(cam_np.max())
        if hi > lo:
            cam_np = (cam_np - lo) / (hi - lo)
        else:
            cam_np = np.zeros(output_size, dtype=np.float32)

        return cam_np, cls_idx, confidence


def overlay_cam_on_rgb(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] heatmap onto a uint8 RGB image."""
    h, w = image_rgb.shape[:2]
    hm = heatmap.astype(np.float32)
    if hm.shape[:2] != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    hi = float(hm.max())
    lo = float(hm.min())
    norm = ((hm - lo) / (hi - lo) * 255.0) if hi > lo else np.zeros((h, w), dtype=np.float32)
    colored_bgr = cv2.applyColorMap(np.clip(norm, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
