"""Unified CV inspection service & typed EvidenceItem builder for FactoryMind v2."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

from backend.contracts import EvidenceItem
from backend.cv.config import OWN_DEFECT_CLASSES, resolve_repo_path
from backend.cv.preprocess import ImagePreprocessor, PreprocessConfig, extract_exif_timestamp
from backend.cv.viz.gradcam import EfficientNetGradCAM, overlay_cam_on_rgb
from backend.cv.viz.plots import overlay_anomaly_heatmap


@dataclass
class InspectionResult:
    filename: str
    rgb_preprocessed: np.ndarray
    anomaly_score: float
    threshold: float
    is_anomalous: bool
    anomaly_map: np.ndarray
    heatmap_overlay: np.ndarray
    predicted_defect: str
    class_probabilities: Dict[str, float]
    gradcam_overlay: Optional[np.ndarray]
    exif_timestamp: Optional[str]
    image_sha256: str
    model_version: str


def compute_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_threshold_tradeoff(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Dict[str, Any]:
    """Compute live precision, recall, F1, FPR, and confusion counts at ``threshold``."""
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    preds = (sc >= threshold).astype(np.int64)

    tp = int(np.sum((preds == 1) & (yt == 1)))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    fn = int(np.sum((preds == 0) & (yt == 1)))
    tn = int(np.sum((preds == 0) & (yt == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _heuristic_spatial_anomaly_map(rgb: np.ndarray) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Deterministic visual saliency/anomaly fallback when trained checkpoints are not yet loaded.

    Computes local Laplacian edge-irregularity + color-deviation energy map normalized to [0, 1]
    so the UI remains interactive before model weights are trained.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    resid = np.abs(gray - blur)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    energy = 0.65 * resid + 0.35 * (lap / (float(lap.max()) + 1e-6))
    amap = cv2.GaussianBlur(energy, (21, 21), 4.0)
    max_val = float(amap.max())
    score = float(np.clip(max_val * 1.4, 0.0, 1.0))

    # Produce soft fallback class distribution
    probs = {cls: 0.04 for cls in OWN_DEFECT_CLASSES}
    if score < 0.35:
        probs["normal"] = 0.80
    else:
        # Rough heuristic between top/center/edge energy
        h = amap.shape[0]
        top_e = float(amap[: h // 3].mean())
        mid_e = float(amap[h // 3 : 2 * h // 3].mean())
        if top_e > mid_e * 1.15:
            probs["cap_tilted"] = 0.62
            probs["missing_seal"] = 0.22
        else:
            probs["dent"] = 0.48
            probs["label_skewed_wrinkled"] = 0.36
    total = sum(probs.values())
    probs = {k: v / total for k, v in probs.items()}
    return score, amap.astype(np.float32), probs


class CVInspectorService:
    """Runs PatchCore anomaly localization and EfficientNet-B0 defect classification."""

    def __init__(
        self,
        patchcore_dir: Optional[str | Path] = "models/cv/patchcore",
        classifier_dir: Optional[str | Path] = "models/cv/classifier",
        preprocess_config: Optional[PreprocessConfig] = None,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.preprocessor = ImagePreprocessor(preprocess_config or PreprocessConfig())
        self.patchcore = None
        self.classifier = None
        self.class_names: List[str] = list(OWN_DEFECT_CLASSES)
        self.default_threshold: float = 0.50

        if patchcore_dir is not None:
            p_dir = resolve_repo_path(patchcore_dir)
            if (p_dir / "memory_bank.pt").exists() and (p_dir / "patchcore_meta.json").exists():
                from backend.cv.patchcore.model import PatchCoreModel

                self.patchcore = PatchCoreModel.load(p_dir, pretrained=False, device=device)
                self.default_threshold = float(self.patchcore.threshold)

        if classifier_dir is not None:
            c_dir = resolve_repo_path(classifier_dir)
            if (c_dir / "efficientnet_b0.pt").exists() and (c_dir / "classifier_meta.json").exists():
                from backend.cv.classifier.train import load_classifier_checkpoint

                self.classifier, meta = load_classifier_checkpoint(c_dir, device=device)
                self.class_names = list(meta["class_names"])

    def inspect_image(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        filename: Optional[str] = None,
        threshold_override: Optional[float] = None,
        raw_bytes: Optional[bytes] = None,
        compute_gradcam: bool = True,
    ) -> InspectionResult:
        exif_ts: Optional[str] = None
        if isinstance(image, (str, Path)):
            path = Path(image)
            filename = filename or path.name
            exif_ts = extract_exif_timestamp(path)
            if raw_bytes is None and path.exists():
                raw_bytes = path.read_bytes()
            with Image.open(path) as pil:
                proc = self.preprocessor.process_image(pil, return_tensor=True, crop=True)
        else:
            filename = filename or "uploaded_image.png"
            proc = self.preprocessor.process_image(image, return_tensor=True, crop=True)

        if raw_bytes is None:
            raw_bytes = proc["rgb_preview"].tobytes()
        sha = compute_bytes_sha256(raw_bytes)

        tensor = proc["image"].unsqueeze(0).to(self.device)
        rgb = proc["rgb_preview"]

        # Track A: PatchCore anomaly score & spatial heatmap
        model_parts: List[str] = []
        if self.patchcore is not None:
            pc_pred = self.patchcore.predict_batch(tensor)[0]
            anomaly_score = float(pc_pred.image_score)
            anomaly_map = pc_pred.anomaly_map
            thr = float(threshold_override if threshold_override is not None else self.patchcore.threshold)
            model_parts.append("patchcore_wrn50")
        else:
            anomaly_score, anomaly_map, fallback_probs = _heuristic_spatial_anomaly_map(rgb)
            thr = float(threshold_override if threshold_override is not None else self.default_threshold)
            model_parts.append("saliency_fallback")

        heatmap_overlay = overlay_anomaly_heatmap(rgb, anomaly_map, alpha=0.45)

        # Track B: EfficientNet-B0 defect class probabilities & Grad-CAM
        gradcam_overlay: Optional[np.ndarray] = None
        if self.classifier is not None:
            with torch.no_grad():
                logits = self.classifier(tensor)
                probs_t = torch.softmax(logits, dim=1)[0].cpu().numpy()
            class_probs = {
                self.class_names[i]: float(probs_t[i]) for i in range(len(self.class_names))
            }
            pred_idx = int(np.argmax(probs_t))
            predicted_defect = self.class_names[pred_idx]
            model_parts.append("efficientnet_b0")
            if compute_gradcam:
                try:
                    with EfficientNetGradCAM(self.classifier) as cam:
                        cam_map, _, _ = cam.generate(tensor, target_class=pred_idx)
                    gradcam_overlay = overlay_cam_on_rgb(rgb, cam_map, alpha=0.45)
                except Exception:
                    gradcam_overlay = None
        else:
            if self.patchcore is not None:
                # Derive binary normal vs anomaly probs if only PatchCore is loaded
                p_anom = float(1.0 / (1.0 + np.exp(-(anomaly_score - thr))))
                class_probs = {"normal": 1.0 - p_anom, "anomaly": p_anom}
                predicted_defect = "anomaly" if anomaly_score >= thr else "normal"
            else:
                class_probs = fallback_probs
                predicted_defect = max(class_probs.items(), key=lambda kv: kv[1])[0]
            if compute_gradcam and gradcam_overlay is None:
                # Spatial gradient-magnitude attribution fallback when classifier weights are absent
                gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
                gmag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (19, 19), 3.0)
                gmag = (gmag - gmag.min()) / (gmag.max() - gmag.min() + 1e-6)
                gradcam_overlay = overlay_cam_on_rgb(rgb, gmag.astype(np.float32), alpha=0.45)

        return InspectionResult(
            filename=filename,
            rgb_preprocessed=rgb,
            anomaly_score=anomaly_score,
            threshold=thr,
            is_anomalous=(anomaly_score >= thr),
            anomaly_map=anomaly_map,
            heatmap_overlay=heatmap_overlay,
            predicted_defect=predicted_defect,
            class_probabilities=class_probs,
            gradcam_overlay=gradcam_overlay,
            exif_timestamp=exif_ts,
            image_sha256=sha,
            model_version="+".join(model_parts),
        )


def build_image_evidence(
    inspection: InspectionResult,
    tenant_id: str,
    asset_id: str,
    batch_id: Optional[str] = None,
    operator_id: Optional[str] = None,
    corrected_label: Optional[str] = None,
    correction_notes: str = "",
    link_quality: str = "exact_timestamp",
    content_pointer: Optional[str] = None,
    license_scope: str = "internal_coursework",
) -> EvidenceItem:
    """Construct a typed `EvidenceItem` (`type='image'`) compatible with `backend/contracts.py`."""
    now_iso = datetime.now(timezone.utc).isoformat()
    ts = inspection.exif_timestamp or now_iso
    ev_id = f"EV-IMG-{asset_id}-{uuid.uuid4().hex[:6].upper()}"

    final_label = corrected_label.strip() if corrected_label else inspection.predicted_defect
    was_corrected = bool(corrected_label and corrected_label.strip() != inspection.predicted_defect)

    metadata: Dict[str, Any] = {
        "filename": inspection.filename,
        "anomaly_score": round(float(inspection.anomaly_score), 6),
        "threshold": round(float(inspection.threshold), 6),
        "is_anomalous": bool(inspection.is_anomalous),
        "predicted_defect": inspection.predicted_defect,
        "final_defect_label": final_label,
        "class_probabilities": {
            k: round(float(v), 6) for k, v in inspection.class_probabilities.items()
        },
        "operator_corrected": was_corrected,
        "operator_id": operator_id,
        "correction_notes": correction_notes,
        "exif_timestamp": inspection.exif_timestamp,
        "recorded_at_utc": now_iso,
    }

    return EvidenceItem(
        evidence_id=ev_id,
        type="image",
        tenant_id=tenant_id,
        source_id=inspection.filename,
        hash=inspection.image_sha256,
        event_range={"start": ts, "end": ts},
        asset_id=asset_id,
        batch_id=batch_id,
        content_pointer=content_pointer or f"images://{asset_id}/{inspection.filename}",
        model_version=inspection.model_version,
        attribution=(
            f"Operator-verified ({operator_id})"
            if operator_id
            else "FactoryMind v2 CV Inspector"
        ),
        license_scope=license_scope,
        link_quality=link_quality,  # type: ignore[arg-type]
        metadata=metadata,
    )


def save_image_evidence(
    evidence: EvidenceItem,
    store_path: str | Path = "artifacts/cv/evidence/operator_corrections.jsonl",
) -> Path:
    """Append a typed `EvidenceItem` JSON record to the local JSONL evidence store."""
    out = resolve_repo_path(store_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(evidence.model_dump()) + "\n")
    return out


def load_image_evidence_history(
    store_path: str | Path = "artifacts/cv/evidence/operator_corrections.jsonl",
) -> List[EvidenceItem]:
    """Load previously saved typed `EvidenceItem` records from JSONL."""
    src = resolve_repo_path(store_path)
    if not src.exists():
        return []
    items: List[EvidenceItem] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(EvidenceItem(**json.loads(line)))
    return items
