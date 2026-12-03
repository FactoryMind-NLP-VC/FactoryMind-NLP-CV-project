"""Image preprocessing pipeline: RGB conversion, EXIF extraction, ROI crop, resize/center-crop, LAB-CLAHE, bilateral filter, ImageNet norm & NN mask resize."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image, ImageOps

from backend.cv.config import IMAGENET_MEAN, IMAGENET_STD


EXIF_TAG_NAMES = {v: k for k, v in ExifTags.TAGS.items()}
EXIF_DATETIME_TAGS = ("DateTimeOriginal", "DateTimeDigitized", "DateTime")


@dataclass
class PreprocessConfig:
    """Configurable preprocessing settings for Member 1 CV pipelines."""

    resize_size: int = 256
    crop_size: int = 224
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    use_bilateral_denoise: bool = False
    bilateral_d: int = 5
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    roi: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2) pixels or [0..1] norm
    roi_normalized: bool = False
    normalize: bool = True
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD


def extract_exif_metadata(image_path: str | Path) -> Dict[str, Any]:
    """Extract EXIF timestamp and basic camera metadata without failing on stripped images."""
    meta: Dict[str, Any] = {"timestamp_iso": None, "raw_datetime": None, "exif_present": False}
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return meta
            meta["exif_present"] = True
            tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
            for key in EXIF_DATETIME_TAGS:
                if key in tag_map and tag_map[key]:
                    raw = str(tag_map[key]).strip()
                    meta["raw_datetime"] = raw
                    try:
                        dt = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
                        meta["timestamp_iso"] = dt.replace(tzinfo=timezone.utc).isoformat()
                    except ValueError:
                        meta["timestamp_iso"] = raw
                    break
            for cam_key in ("Make", "Model", "Orientation"):
                if cam_key in tag_map:
                    meta[cam_key.lower()] = str(tag_map[cam_key])
    except Exception:
        return meta
    return meta


def extract_exif_timestamp(image_path: str | Path) -> Optional[str]:
    """Return ISO timestamp string from EXIF if present, else None."""
    return extract_exif_metadata(image_path).get("timestamp_iso")


def to_rgb(image: Union[np.ndarray, Image.Image], input_is_bgr: bool = False) -> np.ndarray:
    """Convert PIL Image or NumPy array (gray, BGR, BGRA, RGBA, RGB) into uint8 HxWx3 RGB."""
    if isinstance(image, Image.Image):
        img = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    channels = arr.shape[2]
    if channels == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    if channels == 4:
        code = cv2.COLOR_BGRA2RGB if input_is_bgr else cv2.COLOR_RGBA2RGB
        return cv2.cvtColor(arr, code)
    if channels == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if input_is_bgr else arr.copy()
    raise ValueError(f"Unsupported channel count: {channels}")


def crop_roi(
    image_rgb: np.ndarray,
    roi: Optional[Tuple[float, float, float, float]],
    roi_normalized: bool = False,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Crop an image (and optional mask) to ROI (x1, y1, x2, y2)."""
    if roi is None:
        return image_rgb, mask

    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = roi
    if roi_normalized:
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h

    ix1 = max(0, min(w - 1, int(round(x1))))
    iy1 = max(0, min(h - 1, int(round(y1))))
    ix2 = max(ix1 + 1, min(w, int(round(x2))))
    iy2 = max(iy1 + 1, min(h, int(round(y2))))

    cropped_img = image_rgb[iy1:iy2, ix1:ix2]
    cropped_mask = mask[iy1:iy2, ix1:ix2] if mask is not None else None
    return cropped_img, cropped_mask


def apply_clahe_lab(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly on the L channel in CIE LAB color space and convert back to RGB."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)


def apply_bilateral_denoise(
    image_rgb: np.ndarray,
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Edge-preserving bilateral denoising."""
    return cv2.bilateralFilter(image_rgb, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def resize_and_center_crop(
    image_rgb: np.ndarray,
    resize_size: int = 256,
    crop_size: int = 224,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resize image to (resize_size, resize_size) and center-crop to (crop_size, crop_size).

    Masks are resized strictly with nearest-neighbor interpolation (cv2.INTER_NEAREST).
    """
    if crop_size > resize_size:
        raise ValueError(f"crop_size ({crop_size}) cannot exceed resize_size ({resize_size}).")

    interp = cv2.INTER_AREA if min(image_rgb.shape[:2]) > resize_size else cv2.INTER_LINEAR
    resized_img = cv2.resize(image_rgb, (resize_size, resize_size), interpolation=interp)

    top = (resize_size - crop_size) // 2
    left = (resize_size - crop_size) // 2
    cropped_img = resized_img[top : top + crop_size, left : left + crop_size]

    cropped_mask: Optional[np.ndarray] = None
    if mask is not None:
        resized_mask = cv2.resize(
            mask.astype(np.uint8),
            (resize_size, resize_size),
            interpolation=cv2.INTER_NEAREST,
        )
        cropped_mask = resized_mask[top : top + crop_size, left : left + crop_size]

    return cropped_img, cropped_mask


def imagenet_normalize(
    image_rgb: np.ndarray,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert uint8 RGB image (H, W, 3) to normalized float32 tensor (3, H, W)."""
    arr = image_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


def denormalize_imagenet(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to uint8 (H, W, 3) RGB numpy array."""
    t = tensor.detach().cpu().clone()
    mean_t = torch.tensor(mean, dtype=t.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=t.dtype).view(3, 1, 1)
    t = (t * std_t + mean_t).clamp(0.0, 1.0)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


class ImagePreprocessor:
    """End-to-end preprocessing pipeline shared across training, evaluation, and UI inspection."""

    def __init__(self, config: Optional[PreprocessConfig] = None) -> None:
        self.config = config or PreprocessConfig()

    def process_image(
        self,
        image: Union[np.ndarray, Image.Image],
        mask: Optional[np.ndarray] = None,
        input_is_bgr: bool = False,
        return_tensor: bool = True,
        crop: bool = True,
    ) -> Dict[str, Any]:
        cfg = self.config
        rgb = to_rgb(image, input_is_bgr=input_is_bgr)
        rgb, proc_mask = crop_roi(rgb, cfg.roi, roi_normalized=cfg.roi_normalized, mask=mask)

        if cfg.use_bilateral_denoise:
            rgb = apply_bilateral_denoise(
                rgb,
                d=cfg.bilateral_d,
                sigma_color=cfg.bilateral_sigma_color,
                sigma_space=cfg.bilateral_sigma_space,
            )

        if cfg.use_clahe:
            rgb = apply_clahe_lab(
                rgb,
                clip_limit=cfg.clahe_clip_limit,
                tile_grid_size=cfg.clahe_tile_grid_size,
            )

        if crop:
            rgb, proc_mask = resize_and_center_crop(
                rgb,
                resize_size=cfg.resize_size,
                crop_size=cfg.crop_size,
                mask=proc_mask,
            )
        else:
            rgb = cv2.resize(
                rgb,
                (cfg.resize_size, cfg.resize_size),
                interpolation=cv2.INTER_AREA if min(rgb.shape[:2]) > cfg.resize_size else cv2.INTER_LINEAR,
            )
            if proc_mask is not None:
                proc_mask = cv2.resize(
                    proc_mask.astype(np.uint8),
                    (cfg.resize_size, cfg.resize_size),
                    interpolation=cv2.INTER_NEAREST,
                )

        output_img: Union[np.ndarray, torch.Tensor]
        if return_tensor:
            output_img = (
                imagenet_normalize(rgb, mean=cfg.mean, std=cfg.std)
                if cfg.normalize
                else torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
            )
        else:
            output_img = rgb

        return {"image": output_img, "rgb_preview": rgb, "mask": proc_mask}

    def process_file(
        self,
        image_path: str | Path,
        mask: Optional[np.ndarray] = None,
        return_tensor: bool = True,
        crop: bool = True,
    ) -> Dict[str, Any]:
        exif_meta = extract_exif_metadata(image_path)
        with Image.open(image_path) as img:
            out = self.process_image(
                img,
                mask=mask,
                input_is_bgr=False,
                return_tensor=return_tensor,
                crop=crop,
            )
        out["exif"] = exif_meta
        return out
