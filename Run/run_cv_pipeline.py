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
from backend.cv.datasets.mvtec import load_mvtec_dataset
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
    parser.add_argument("--own-dir", default="data/raw/own_photos")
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
            train_samples = load_visa_dataset(categories=args.categories, split="train")
            test_samples = load_visa_dataset(categories=args.categories, split="test")
        elif args.dataset == "mvtec_ad":
            train_samples = load_mvtec_dataset(
                categories=args.categories,
                split="train",
                academic_benchmark=True,
                commercial_context=False,
            )
            test_samples = load_mvtec_dataset(
                categories=args.categories,
                split="test",
                academic_benchmark=True,
                commercial_context=False,
            )
        else:
            report = prepare_own_photo_splits(root_dir=args.own_dir, seed=args.seed)
            train_samples = report.splits["train"]
            test_samples = report.splits["val"]

        res = train_patchcore(
            train_samples=train_samples,
            val_samples=test_samples,
            config=PatchCoreConfig(coreset_ratio=args.coreset_ratio, seed=args.seed),
            save_dir=resolve_repo_path(cfg.models_root / "patchcore"),
        )
        print(json.dumps({"fit_stats": res["fit_stats"], "val_stats": res["val_stats"], "saved_dir": res["saved_dir"]}, indent=2))

    elif args.task == "classifier":
        report = prepare_own_photo_splits(root_dir=args.own_dir, seed=args.seed)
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
        report = prepare_own_photo_splits(root_dir=args.own_dir, seed=args.seed)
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
