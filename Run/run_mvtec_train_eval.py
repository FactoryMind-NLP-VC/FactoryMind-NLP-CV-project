# -*- coding: utf-8 -*-
"""MVTec AD (bottle + tile) zero-leakage training, held-out evaluation, and demo_images export."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv.augment import get_classifier_eval_transforms, get_patchcore_transforms
from backend.cv.classical.baseline import ClassicalAnomalyDetector, ClassicalDefectClassifier
from backend.cv.classifier.train import (
    ClassifierTrainConfig,
    load_classifier_checkpoint,
    train_efficientnet_classifier,
)
from backend.cv.config import CVConfig, resolve_repo_path, set_seed
from backend.cv.datasets.base import CVImageDataset, CVSample
from backend.cv.datasets.mvtec import (
    load_mvtec_dataset,
    resolve_mvtec_root,
    verify_zero_split_leakage,
)
from backend.cv.eval.metrics import (
    benchmark_cpu_latency,
    compute_classification_metrics,
    compute_image_anomaly_metrics,
    compute_pixel_auroc,
)
from backend.cv.patchcore.model import PatchCoreConfig, PatchCoreModel
from backend.cv.patchcore.train import train_patchcore
from backend.cv.preprocess import ImagePreprocessor, PreprocessConfig


def _stratified_split(
    samples: Sequence[CVSample],
    fracs: Tuple[float, float, float],
    seed: int = 42,
) -> Tuple[List[CVSample], List[CVSample], List[CVSample]]:
    rng = np.random.default_rng(seed)
    by_label: Dict[str, List[CVSample]] = defaultdict(list)
    for s in samples:
        by_label[s.label].append(s)

    part_a, part_b, part_c = [], [], []
    for lbl in sorted(by_label):
        grp = list(by_label[lbl])
        idx = rng.permutation(len(grp))
        grp = [grp[i] for i in idx]
        n = len(grp)
        n_a = max(1, int(round(fracs[0] * n)))
        n_b = max(1, int(round(fracs[1] * n))) if n >= 3 else 0
        if n_a + n_b >= n and n >= 3:
            n_a = max(1, n - 2)
            n_b = 1
        part_a.extend(grp[:n_a])
        part_b.extend(grp[n_a : n_a + n_b])
        part_c.extend(grp[n_a + n_b :])
    return part_a, part_b, part_c


def _load_rgb_arrays(samples: Sequence[CVSample], size: int = 224) -> List[np.ndarray]:
    prep = ImagePreprocessor(PreprocessConfig(resize_size=size, crop_size=size, use_clahe=True))
    out: List[np.ndarray] = []
    for s in samples:
        with Image.open(s.image_path) as pil:
            out.append(prep.process_image(pil, return_tensor=False, crop=True)["rgb_preview"])
    return out


def export_demo_images(
    heldout_test: Sequence[CVSample],
    demo_dir: Path,
) -> List[Dict[str, Any]]:
    """Export one representative image per (category, raw_defect) strictly from held-out test split."""
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    picked: Dict[Tuple[str, str], CVSample] = {}
    for s in heldout_test:
        key = (s.category, s.image_path.parent.name)
        if key not in picked:
            picked[key] = s

    manifest: List[Dict[str, Any]] = []
    for (cat, defect), s in sorted(picked.items()):
        out_name = f"{cat}_{defect}_{s.image_path.name}"
        dst = demo_dir / out_name
        shutil.copy2(s.image_path, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        manifest.append(
            {
                "filename": out_name,
                "category": cat,
                "raw_defect": defect,
                "label": s.label,
                "is_anomaly": bool(s.is_anomaly),
                "split": "heldout_test",
                "sha256": sha,
            }
        )
    (demo_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_mvtec_pipeline(
    categories: Sequence[str] = ("bottle", "tile"),
    max_pc_train: int = 120,
    stage1_epochs: int = 5,
    stage2_epochs: int = 8,
    coreset_ratio: float = 0.10,
    seed: int = 42,
    prefer_pretrained: bool = True,
    eval_only: bool = False,
) -> Dict[str, Any]:
    cfg = CVConfig(seed=seed)
    set_seed(seed)
    mvtec_root = resolve_mvtec_root()
    print(f"[MVTec AD] Loading categories={list(categories)} from {mvtec_root}", flush=True)

    train_samples = load_mvtec_dataset(
        mvtec_root=mvtec_root,
        categories=categories,
        split="train",
        academic_benchmark=True,
    )
    test_samples = load_mvtec_dataset(
        mvtec_root=mvtec_root,
        categories=categories,
        split="test",
        academic_benchmark=True,
    )

    # Verify zero leakage between official train and test splits
    leak_official = verify_zero_split_leakage(train_samples, test_samples, max_phash_distance=0)
    print(f"[Leakage Check] Official train vs test: {leak_official}", flush=True)

    # Build unified class list across normal + all defect classes
    class_names = ["normal"] + sorted({s.label for s in test_samples if s.label != "normal"})
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    for s in train_samples:
        s.label_idx = class_to_idx[s.label]
    for s in test_samples:
        s.label_idx = class_to_idx[s.label]

    # 1) PatchCore splits (normal-only from train/good; never touches test)
    by_cat_train: Dict[str, List[CVSample]] = defaultdict(list)
    for s in train_samples:
        by_cat_train[s.category].append(s)

    pc_train: List[CVSample] = []
    pc_val_normal: List[CVSample] = []
    per_cat_cap = max(10, max_pc_train // max(1, len(by_cat_train)))
    rng = np.random.default_rng(seed)
    for cat in sorted(by_cat_train):
        grp = list(by_cat_train[cat])
        idx = rng.permutation(len(grp))
        grp = [grp[i] for i in idx][: per_cat_cap + 15]
        n_val = max(5, int(round(0.15 * len(grp))))
        pc_val_normal.extend(grp[:n_val])
        pc_train.extend(grp[n_val : n_val + per_cat_cap])

    # 2) Classifier splits: train/good + 55% of test -> cls_train; 15% of test -> cls_val; 30% of test -> heldout_test
    cls_train_test_part, cls_val, heldout_test = _stratified_split(test_samples, (0.55, 0.15, 0.30), seed=seed)
    # Include normal samples from train/good balanced with defects
    cls_train_normals = pc_train[: min(len(pc_train), 60)]
    cls_train = cls_train_normals + [s for s in cls_train_test_part if s.is_anomaly]

    leak_cls_tr = verify_zero_split_leakage(cls_train, heldout_test, max_phash_distance=0)
    leak_cls_va = verify_zero_split_leakage(cls_val, heldout_test, max_phash_distance=0)
    print(f"[Leakage Check] cls_train vs heldout_test: {leak_cls_tr}", flush=True)
    print(f"[Leakage Check] cls_val   vs heldout_test: {leak_cls_va}", flush=True)
    print(
        f"[Splits] pc_train={len(pc_train)}, pc_val_normal={len(pc_val_normal)}, "
        f"cls_train={len(cls_train)}, cls_val={len(cls_val)}, heldout_test={len(heldout_test)}",
        flush=True,
    )

    patchcore_dir = resolve_repo_path(cfg.models_root / "patchcore")
    classifier_dir = resolve_repo_path(cfg.models_root / "classifier")

    # 3) Train Classical Baselines
    print("[Classical] Fitting ClassicalAnomalyDetector + ClassicalDefectClassifier...", flush=True)
    cls_train_imgs = _load_rgb_arrays(cls_train)
    pc_train_imgs = _load_rgb_arrays(pc_train)
    heldout_imgs = _load_rgb_arrays(heldout_test)

    classical_anom = ClassicalAnomalyDetector(seed=seed).fit(pc_train_imgs)
    classical_clf = ClassicalDefectClassifier(seed=seed).fit(
        cls_train_imgs, [s.label_idx for s in cls_train], class_names
    )
    classical_anom_scores = classical_anom.score_samples(heldout_imgs)
    classical_anom_metrics = compute_image_anomaly_metrics(
        [int(s.is_anomaly) for s in heldout_test], classical_anom_scores
    )
    classical_clf_preds = classical_clf.predict(heldout_imgs)
    classical_clf_metrics = compute_classification_metrics(
        [s.label_idx for s in heldout_test], classical_clf_preds, class_names=class_names
    )

    # 4) Train or Load Track A: PatchCore
    if eval_only and (patchcore_dir / "memory_bank.pt").exists():
        print(f"[PatchCore] Loading saved checkpoint from {patchcore_dir}...", flush=True)
        pc_model = PatchCoreModel.load(patchcore_dir, pretrained=None, device="cpu")
    else:
        print("[PatchCore] Training WideResNet50 PatchCore on normal-only train split...", flush=True)
        try:
            pc_res = train_patchcore(
                train_samples=pc_train,
                val_samples=pc_val_normal,
                config=PatchCoreConfig(pretrained=prefer_pretrained, coreset_ratio=coreset_ratio, seed=seed),
                batch_size=8,
                target_fpr=0.05,
                save_dir=patchcore_dir,
            )
        except Exception as exc:
            if not prefer_pretrained:
                raise
            print(f"[PatchCore] Pretrained weights unavailable ({exc}); falling back to pretrained=False...", flush=True)
            pc_res = train_patchcore(
                train_samples=pc_train,
                val_samples=pc_val_normal,
                config=PatchCoreConfig(pretrained=False, coreset_ratio=coreset_ratio, seed=seed),
                batch_size=8,
                target_fpr=0.05,
                save_dir=patchcore_dir,
            )
        pc_model = pc_res["model"]

    # 5) Train or Load Track B: EfficientNet-B0
    cls_summary: Dict[str, Any] = {}
    if eval_only and (classifier_dir / "efficientnet_b0.pt").exists():
        print(f"[Classifier] Loading saved checkpoint from {classifier_dir}...", flush=True)
        eff_model, cls_meta = load_classifier_checkpoint(classifier_dir, device="cpu")
        cls_summary = cls_meta.get("metrics", {})
    else:
        print("[Classifier] Training EfficientNet-B0 two-stage classifier...", flush=True)
        try:
            cls_cfg = ClassifierTrainConfig(
                num_classes=len(class_names),
                class_names=tuple(class_names),
                pretrained=prefer_pretrained,
                batch_size=16,
                stage1_epochs=stage1_epochs,
                stage2_epochs=stage2_epochs,
                stage2_lr=1e-4,
                seed=seed,
                run_name="mvtec_bottle_tile_effnet_b0",
            )
            cls_res = train_efficientnet_classifier(
                train_samples=cls_train,
                val_samples=cls_val,
                config=cls_cfg,
                save_dir=classifier_dir,
            )
        except Exception as exc:
            if not prefer_pretrained:
                raise
            print(f"[Classifier] Pretrained weights unavailable ({exc}); falling back to pretrained=False...", flush=True)
            cls_cfg = ClassifierTrainConfig(
                num_classes=len(class_names),
                class_names=tuple(class_names),
                pretrained=False,
                batch_size=16,
                stage1_epochs=2,
                stage2_epochs=3,
                seed=seed,
                run_name="mvtec_bottle_tile_effnet_b0_nopre",
            )
            cls_res = train_efficientnet_classifier(
                train_samples=cls_train,
                val_samples=cls_val,
                config=cls_cfg,
                save_dir=classifier_dir,
            )
        eff_model = cls_res["model"]
        cls_summary = cls_res["summary"]

    # 6) Evaluate strictly on heldout_test (and PatchCore on full test)
    prep = ImagePreprocessor(PreprocessConfig())
    pc_tf = get_patchcore_transforms(prep.config.resize_size, prep.config.crop_size)
    eff_tf = get_classifier_eval_transforms(prep.config.resize_size, prep.config.crop_size)

    def _eval_patchcore(samples: Sequence[CVSample]) -> Dict[str, Any]:
        ds = CVImageDataset(samples, preprocessor=prep, transform=pc_tf, return_mask=True)
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        y_true, y_scores, gt_masks, pred_maps = [], [], [], []
        for batch in loader:
            preds = pc_model.predict_batch(batch["image"])
            y_scores.extend(p.image_score for p in preds)
            pred_maps.extend(p.anomaly_map for p in preds)
            y_true.extend(batch["is_anomaly"].tolist())
            gt_masks.extend(batch["mask"].numpy())
        img_m = compute_image_anomaly_metrics(y_true, y_scores)
        pix_auroc = compute_pixel_auroc(np.asarray(gt_masks), np.asarray(pred_maps))
        # Threshold metrics at calibrated threshold
        thr = float(pc_model.threshold)
        yt = np.asarray(y_true, dtype=np.int64)
        yp = (np.asarray(y_scores) >= thr).astype(np.int64)
        tp = int(np.sum((yp == 1) & (yt == 1)))
        fp = int(np.sum((yp == 1) & (yt == 0)))
        fn = int(np.sum((yp == 0) & (yt == 1)))
        tn = int(np.sum((yp == 0) & (yt == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "n_samples": len(samples),
            "threshold": thr,
            "image_auroc": img_m["image_auroc"],
            "image_pr_auc": img_m["image_pr_auc"],
            "pixel_auroc": float(pix_auroc),
            "precision_at_thr": float(prec),
            "recall_at_thr": float(rec),
            "f1_at_thr": float(f1),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    pc_heldout_metrics = _eval_patchcore(heldout_test)
    pc_full_test_metrics = _eval_patchcore(test_samples)

    eff_ds = CVImageDataset(heldout_test, preprocessor=prep, transform=eff_tf)
    eff_loader = DataLoader(eff_ds, batch_size=16, shuffle=False, num_workers=0)
    eff_true, eff_pred = [], []
    eff_model.eval()
    with torch.no_grad():
        for batch in eff_loader:
            logits = eff_model(batch["image"])
            eff_pred.extend(torch.argmax(logits, dim=1).cpu().tolist())
            eff_true.extend(batch["label"].tolist())
    eff_metrics = compute_classification_metrics(eff_true, eff_pred, class_names=class_names)

    # Latency benchmark on CPU
    sample_tensor = eff_ds[0]["image"].unsqueeze(0)
    pc_latency = benchmark_cpu_latency(lambda x: pc_model.predict_batch(x), sample_tensor, warmup_runs=2, timed_runs=8)
    eff_latency = benchmark_cpu_latency(lambda x: eff_model(x), sample_tensor, warmup_runs=2, timed_runs=8)

    # 7) Export demo_images strictly from heldout_test
    demo_dir = resolve_repo_path("demo_images")
    demo_manifest = export_demo_images(heldout_test, demo_dir)

    report = {
        "dataset": "mvtec_ad",
        "license": "CC BY-NC-SA 4.0 (academic_benchmark_only=true, commercial_allowed=false)",
        "categories": list(categories),
        "class_names": class_names,
        "splits": {
            "pc_train_normal": len(pc_train),
            "pc_val_normal": len(pc_val_normal),
            "cls_train": len(cls_train),
            "cls_val": len(cls_val),
            "heldout_test": len(heldout_test),
            "full_test": len(test_samples),
        },
        "leakage_checks": {
            "official_train_vs_test": leak_official,
            "cls_train_vs_heldout_test": leak_cls_tr,
            "cls_val_vs_heldout_test": leak_cls_va,
        },
        "patchcore_heldout_test": pc_heldout_metrics,
        "patchcore_full_test": pc_full_test_metrics,
        "efficientnet_heldout_test": {
            "accuracy": eff_metrics["accuracy"],
            "macro_f1": eff_metrics["macro_f1"],
            "per_class": eff_metrics["per_class"],
            "best_val_macro_f1": cls_summary.get("best_val_macro_f1"),
            "best_epoch": cls_summary.get("best_epoch"),
        },
        "classical_heldout_test": {
            "anomaly_image_auroc": classical_anom_metrics["image_auroc"],
            "anomaly_image_pr_auc": classical_anom_metrics["image_pr_auc"],
            "classifier_accuracy": classical_clf_metrics["accuracy"],
            "classifier_macro_f1": classical_clf_metrics["macro_f1"],
        },
        "cpu_latency_ms": {
            "patchcore": pc_latency,
            "efficientnet_b0": eff_latency,
        },
        "demo_images_exported": len(demo_manifest),
        "checkpoints": {
            "patchcore_dir": str(patchcore_dir),
            "classifier_dir": str(classifier_dir),
        },
    }

    runs_dir = resolve_repo_path(cfg.artifacts_root / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    report_path = runs_dir / "mvtec_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Saved evaluation report to {report_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & evaluate CV models on MVTec AD (bottle + tile).")
    ap.add_argument("--categories", nargs="+", default=["bottle", "tile"])
    ap.add_argument("--max-pc-train", type=int, default=120)
    ap.add_argument("--stage1-epochs", type=int, default=5)
    ap.add_argument("--stage2-epochs", type=int, default=8)
    ap.add_argument("--coreset-ratio", type=float, default=0.10)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_mvtec_pipeline(
        categories=args.categories,
        max_pc_train=args.max_pc_train,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        coreset_ratio=args.coreset_ratio,
        seed=args.seed,
        prefer_pretrained=not args.no_pretrained,
        eval_only=args.eval_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
