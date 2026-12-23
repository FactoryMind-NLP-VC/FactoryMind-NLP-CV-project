"""CLI runner for Member 1: Computer Vision & Defect Localization (PatchCore, EfficientNet-B0, Classical, Ablations).

Usage examples (from repository root on Windows D: drive):
  python Run/run_cv_pipeline.py --task patchcore --dataset visa --categories capsules pipe_fryum
  python Run/run_cv_pipeline.py --task classifier --own-dir data/raw/own_photos
  python Run/run_cv_pipeline.py --task ablations --own-dir data/raw/own_photos
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from backend.cv.classifier.train import ClassifierTrainConfig, train_efficientnet_classifier
from backend.cv.config import CVConfig, resolve_repo_path, set_seed
from backend.cv.datasets.mvtec import load_mvtec_dataset, resolve_mvtec_root
from backend.cv.datasets.own_photos import prepare_own_photo_splits
from backend.cv.datasets.visa import load_visa_dataset
from backend.cv.eval.ablations import (
    export_ablation_report,
    run_classifier_ablation_suite,
    run_patchcore_coreset_ablation,
)
from backend.cv.patchcore.model import PatchCoreConfig
from backend.cv.patchcore.train import train_patchcore


def main() -> None:
    parser = argparse.ArgumentParser(description="FactoryMind v2 — Member 1 CV Pipeline Runner")
    parser.add_argument(
        "--task",
        choices=["patchcore", "classifier", "ablations"],
        required=True,
    )
    parser.add_argument("--dataset", choices=["visa", "mvtec_ad", "own_photos"], default="visa")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--visa-dir", default="data/raw/visa")
    parser.add_argument("--mvtec-dir", default=None, help="MVTec AD root (defaults to MVTEC_AD_DIR env var or data/raw/mvtec_ad).")
    parser.add_argument("--own-dir", default="data/raw/own_photos")
    parser.add_argument("--max-train-images", type=int, default=150, help="Cap normal train images on CPU (0 = all).")
    parser.add_argument("--max-val-images", type=int, default=100, help="Cap val/calibration images on CPU (0 = all).")
    parser.add_argument("--coreset-ratio", type=float, default=0.10)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=15)
    parser.add_argument("--orientation-sensitive", action="store_true")
    parser.add_argument("--use-mlflow", action="store_true")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = CVConfig(seed=args.seed)
    set_seed(args.seed)

    if args.task == "patchcore":
        if args.dataset == "visa":
            visa_root = resolve_repo_path(args.visa_dir)
            if not visa_root.exists():
                raise FileNotFoundError(
                    f"VisA dataset not found at {visa_root}. Download VisA there or use '--dataset own_photos'."
                )
            cats = None if (args.categories and "all" in args.categories) else (args.categories if args.categories else ["capsules"])
            print(f"[PatchCore] Loading VisA categories={cats or 'ALL'} from {visa_root}...", flush=True)
            train_samples = load_visa_dataset(visa_root=visa_root, categories=cats, split="train")
            test_samples = load_visa_dataset(visa_root=visa_root, categories=cats, split="test")
        elif args.dataset == "mvtec_ad":
            mvtec_root = resolve_mvtec_root(args.mvtec_dir)
            if not mvtec_root.exists():
                raise FileNotFoundError(
                    f"MVTec AD dataset not found at {mvtec_root}. Set MVTEC_AD_DIR or pass --mvtec-dir (academic only)."
                )
            cats = None if (args.categories and "all" in args.categories) else args.categories
            train_samples = load_mvtec_dataset(mvtec_root=mvtec_root, categories=cats, split="train", academic_benchmark=True)
            test_samples = load_mvtec_dataset(mvtec_root=mvtec_root, categories=cats, split="test", academic_benchmark=True)
        else:
            report = prepare_own_photo_splits(own_root=resolve_repo_path(args.own_dir), seed=args.seed)
            train_samples = report.splits["train"]
            test_samples = report.splits["val"]

        if args.max_train_images > 0 and len(train_samples) > args.max_train_images:
            # Sample evenly across categories so multi-category training covers all classes
            by_cat = {}
            for s in train_samples:
                by_cat.setdefault(s.category, []).append(s)
            per_cat = max(1, args.max_train_images // max(1, len(by_cat)))
            sampled = []
            for c_list in by_cat.values():
                sampled.extend(c_list[:per_cat])
            train_samples = sampled[: args.max_train_images]
        if args.max_val_images > 0 and len(test_samples) > args.max_val_images:
            # Keep balanced normal + anomaly samples across categories
            by_cat_n, by_cat_a = {}, {}
            for s in test_samples:
                (by_cat_a if s.is_anomaly else by_cat_n).setdefault(s.category, []).append(s)
            half = args.max_val_images // 2
            per_n = max(1, half // max(1, len(by_cat_n)))
            per_a = max(1, (args.max_val_images - half) // max(1, len(by_cat_a)))
            norms = [s for lst in by_cat_n.values() for s in lst[:per_n]][:half]
            anoms = [s for lst in by_cat_a.values() for s in lst[:per_a]][: args.max_val_images - len(norms)]
            test_samples = norms + anoms

        print(f"[PatchCore] Fitting on {len(train_samples)} train images, calibrating on {len(test_samples)} val images...", flush=True)
        res = train_patchcore(
            train_samples=train_samples,
            val_samples=test_samples,
            config=PatchCoreConfig(coreset_ratio=args.coreset_ratio, seed=args.seed),
            save_dir=resolve_repo_path(cfg.models_root / "patchcore"),
        )
        print(json.dumps({"fit_stats": res["fit_stats"], "val_stats": res["val_stats"], "saved_dir": res["saved_dir"]}, indent=2))

    elif args.task == "classifier":
        report = prepare_own_photo_splits(own_root=resolve_repo_path(args.own_dir), seed=args.seed)
        train_cfg = ClassifierTrainConfig(
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            orientation_sensitive=args.orientation_sensitive,
            use_mlflow=args.use_mlflow,
            use_wandb=args.use_wandb,
            seed=args.seed,
            run_name="own_photos_efficientnet_b0",
        )
        out = train_efficientnet_classifier(
            train_samples=report.splits["train"],
            val_samples=report.splits["val"],
            config=train_cfg,
            save_dir=resolve_repo_path(cfg.models_root / "classifier"),
        )
        print(json.dumps({"summary": out["summary"], "saved_dir": out["saved_dir"]}, indent=2))

    elif args.task == "ablations":
        report = prepare_own_photo_splits(own_root=resolve_repo_path(args.own_dir), seed=args.seed)
        cls_results = run_classifier_ablation_suite(
            train_samples=report.splits["train"],
            val_samples=report.splits["val"],
            test_samples=report.splits["test"],
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            seed=args.seed,
        )
        pc_results = run_patchcore_coreset_ablation(
            train_samples=report.splits["train"],
            val_samples=report.splits["val"],
            test_samples=report.splits["test"],
            seed=args.seed,
        )
        paths = export_ablation_report(cls_results + pc_results)
        print({k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    main()
