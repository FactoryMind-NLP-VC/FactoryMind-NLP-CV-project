# -*- coding: utf-8 -*-
"""
Run/run_cv_train.py
===================
Member 1 CV Training Pipeline:
  1. Ensures a starter Own Photo Set exists at `data/raw/own_photos/`
     (creates 36 clearly marked `simulated=true` packaging bottle images
     across 6 sessions SESS_01..SESS_06 and all 6 OWN_DEFECT_CLASSES if absent).
  2. Runs pHash deduplication + session-stratified 70/15/15 split.
  3. Trains Track A (PatchCore) -> `models/cv/patchcore/`
  4. Trains Track B (EfficientNet-B0) -> `models/cv/classifier/`
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv.classifier.train import ClassifierTrainConfig, train_efficientnet_classifier
from backend.cv.config import OWN_DEFECT_CLASSES
from backend.cv.datasets.own_photos import prepare_own_photo_splits
from backend.cv.patchcore.model import PatchCoreConfig
from backend.cv.patchcore.train import train_patchcore


def _draw_packaging_sample(
    label: str,
    session_idx: int,
    rng: np.random.Generator,
    size: int = 256,
) -> Image.Image:
    """Render a distinct simulated bottle/cap/label image for starter training."""
    # Vary background brightness & texture per session so pHash treats sessions as distinct.
    base_bg = 120 + ((session_idx * 19) % 100)
    arr = rng.integers(max(40, base_bg - 25), min(255, base_bg + 20), size=(size, size, 3), dtype=np.uint8)
    # Add diagonal/grid stripes varied by session + class to keep dHash distance > 4.
    yy, xx = np.mgrid[0:size, 0:size]
    freq = 12 + session_idx * 5 + OWN_DEFECT_CLASSES.index(label) * 3
    stripe = (((xx + yy * (session_idx % 3 + 1)) // freq) % 2) * 18
    arr = np.clip(arr.astype(np.int16) - stripe[..., None], 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Slight horizontal shift per session
    cx = size // 2 + (session_idx - 3) * 8

    # Bottle body
    body_left, body_top, body_right, body_bottom = cx - 48, 86, cx + 48, 232
    draw.rounded_rectangle([body_left, body_top, body_right, body_bottom], radius=14, fill=(38, 118, 66), outline=(20, 60, 35), width=3)

    # Liquid fill level
    fill_top = 148 if label == "low_fill" else 104
    draw.rectangle([body_left + 6, fill_top, body_right - 6, body_bottom - 6], fill=(22, 82, 42))

    # Bottle neck
    draw.rectangle([cx - 18, 52, cx + 18, 88], fill=(45, 130, 74), outline=(20, 60, 35), width=2)

    # Cap / seal
    if label == "missing_seal":
        # Open rim without cap/seal
        draw.ellipse([cx - 20, 44, cx + 20, 58], fill=(180, 185, 180), outline=(80, 80, 80), width=2)
    elif label == "cap_tilted":
        # Tilted red/orange cap
        draw.polygon([(cx - 24, 34), (cx + 22, 46), (cx + 18, 64), (cx - 28, 52)], fill=(210, 75, 45), outline=(90, 20, 10))
    else:
        draw.rounded_rectangle([cx - 22, 32, cx + 22, 54], radius=5, fill=(205, 55, 45), outline=(90, 20, 10), width=2)

    # Label on body
    if label == "label_skewed_wrinkled":
        draw.polygon([(body_left + 6, 132), (body_right - 4, 152), (body_right - 10, 206), (body_left + 2, 186)], fill=(242, 236, 215), outline=(140, 130, 110))
        draw.line([(body_left + 10, 154), (body_right - 12, 168)], fill=(180, 60, 60), width=3)
        draw.line([(body_left + 8, 174), (body_right - 14, 188)], fill=(90, 90, 90), width=2)
    else:
        draw.rectangle([body_left + 6, 140, body_right - 6, 198], fill=(245, 240, 224), outline=(150, 140, 120), width=2)
        draw.line([(body_left + 14, 160), (body_right - 14, 160)], fill=(40, 90, 150), width=3)
        draw.line([(body_left + 14, 178), (body_right - 20, 178)], fill=(90, 90, 90), width=2)

    # Dent defect
    if label == "dent":
        draw.polygon([(body_right - 18, 118), (body_right + 2, 132), (body_right - 14, 152)], fill=(195, 195, 205), outline=(40, 40, 50))
        draw.ellipse([body_right - 24, 122, body_right - 4, 146], fill=(20, 50, 28), outline=(10, 30, 15), width=2)

    return img


def ensure_starter_own_photos(own_root: Path, overwrite: bool = False) -> Path:
    """Create a simulated 108-image packaging dataset across 18 sessions if absent or undersized."""
    meta_csv = own_root / "metadata.csv"
    if meta_csv.exists() and not overwrite:
        existing_rows = sum(1 for _ in meta_csv.open("r", encoding="utf-8")) - 1
        if existing_rows >= 100:
            return meta_csv

    own_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    sessions = [f"SESS_{i:02d}" for i in range(1, 19)]
    lighting_cycle = ["daylight", "warm_indoor", "cool_led", "daylight", "low_glare", "cool_led"]

    rows: List[Dict[str, str]] = []
    for s_idx, sess in enumerate(sessions, start=1):
        lighting = lighting_cycle[(s_idx - 1) % len(lighting_cycle)]
        for cls_name in OWN_DEFECT_CLASSES:
            cls_dir = own_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{cls_name}_{sess.lower()}.png"
            img_path = cls_dir / fname
            img = _draw_packaging_sample(cls_name, s_idx, rng)
            img.save(img_path)
            rows.append(
                {
                    "image_path": f"{cls_name}/{fname}",
                    "label": cls_name,
                    "session_id": sess,
                    "lighting_condition": lighting,
                    "simulated": "true",
                }
            )

    with meta_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_path", "label", "session_id", "lighting_condition", "simulated"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[CV Data] Generated {len(rows)} simulated starter photos at {own_root}")
    return meta_csv


def run(
    own_root: str | Path = PROJECT_ROOT / "data" / "raw" / "own_photos",
    prefer_pretrained: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run starter dataset prep + PatchCore (Track A) + EfficientNet-B0 (Track B) training.
    Runs on CPU for starter/small splits; use Colab/Kaggle GPU for full VisA or large own_photos."""
    own_path = Path(own_root)
    ensure_starter_own_photos(own_path)

    split_report = prepare_own_photo_splits(own_path, max_hamming_distance=1, seed=seed)
    splits = split_report.splits
    print(f"[CV Data] Split counts (deduped={len(split_report.dedup_result.dropped_paths)}): {split_report.split_counts}")

    patchcore_dir = PROJECT_ROOT / "models" / "cv" / "patchcore"
    classifier_dir = PROJECT_ROOT / "models" / "cv" / "classifier"

    # Track A: PatchCore
    try:
        pc_cfg = PatchCoreConfig(pretrained=prefer_pretrained, coreset_ratio=0.10, seed=seed)
        pc_res = train_patchcore(
            train_samples=splits["train"],
            val_samples=splits["val"],
            config=pc_cfg,
            batch_size=8,
            target_fpr=0.05,
            save_dir=patchcore_dir,
        )
    except Exception as exc:
        if not prefer_pretrained:
            raise
        print(f"[PatchCore] Pretrained weights unavailable ({exc}); training with pretrained=False...")
        pc_cfg = PatchCoreConfig(pretrained=False, coreset_ratio=0.10, seed=seed)
        pc_res = train_patchcore(
            train_samples=splits["train"],
            val_samples=splits["val"],
            config=pc_cfg,
            batch_size=8,
            target_fpr=0.05,
            save_dir=patchcore_dir,
        )
    print(f"[PatchCore] Saved to {pc_res['saved_dir']} | threshold={pc_res['val_stats'].get('threshold')}")

    # Track B: EfficientNet-B0 Classifier
    try:
        cls_cfg = ClassifierTrainConfig(
            pretrained=prefer_pretrained,
            stage1_epochs=8,
            stage2_epochs=12,
            stage2_lr=1e-4,
            batch_size=8,
            seed=seed,
        )
        cls_res = train_efficientnet_classifier(
            train_samples=splits["train"],
            val_samples=splits["val"],
            config=cls_cfg,
            save_dir=classifier_dir,
        )
    except Exception as exc:
        if not prefer_pretrained:
            raise
        print(f"[EfficientNet-B0] Pretrained weights unavailable ({exc}); training with pretrained=False...")
        cls_cfg = ClassifierTrainConfig(
            pretrained=False,
            stage1_epochs=2,
            stage2_epochs=3,
            batch_size=8,
            seed=seed,
        )
        cls_res = train_efficientnet_classifier(
            train_samples=splits["train"],
            val_samples=splits["val"],
            config=cls_cfg,
            save_dir=classifier_dir,
        )
    print(f"[EfficientNet-B0] Saved to {cls_res['saved_dir']} | summary={cls_res['summary']}")

    return {
        "split_counts": split_report.split_counts,
        "patchcore_dir": pc_res["saved_dir"],
        "classifier_dir": cls_res["saved_dir"],
        "classifier_summary": cls_res["summary"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Member 1 CV models (PatchCore + EfficientNet-B0).")
    ap.add_argument("--own-root", default=str(PROJECT_ROOT / "data" / "raw" / "own_photos"))
    ap.add_argument("--no-pretrained", action="store_true", help="Skip downloading ImageNet weights.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(own_root=args.own_root, prefer_pretrained=not args.no_pretrained, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
