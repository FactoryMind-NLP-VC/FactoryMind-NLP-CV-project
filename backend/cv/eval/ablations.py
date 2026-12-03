"""Structured ablation study runner: CLAHE, augmentations, fine-tuning, coreset ratio & domain shift."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from backend.cv.classifier.train import ClassifierTrainConfig, train_efficientnet_classifier
from backend.cv.config import OWN_DEFECT_CLASSES, resolve_repo_path
from backend.cv.datasets.base import CVImageDataset, CVSample
from backend.cv.eval.metrics import (
    compute_classification_metrics,
    compute_image_anomaly_metrics,
)
from backend.cv.patchcore.model import PatchCoreConfig
from backend.cv.patchcore.train import train_patchcore
from backend.cv.preprocess import ImagePreprocessor, PreprocessConfig
from backend.cv.augment import get_classifier_eval_transforms, get_patchcore_transforms

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass
class AblationResult:
    experiment_group: str
    variant: str
    metrics: Dict[str, Any]
    notes: str = ""


def _eval_classifier_on_samples(
    model: torch.nn.Module,
    samples: Sequence[CVSample],
    use_clahe: bool,
    class_names: Sequence[str],
    device: str = "cpu",
) -> Dict[str, Any]:
    prep = ImagePreprocessor(PreprocessConfig(use_clahe=use_clahe))
    tf = get_classifier_eval_transforms(prep.config.resize_size, prep.config.crop_size)
    ds = CVImageDataset(samples, preprocessor=prep, transform=tf)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    y_true: List[int] = []
    y_pred: List[int] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device))
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(batch["label"].tolist())

    return compute_classification_metrics(y_true, y_pred, class_names=class_names)


def _eval_patchcore_on_samples(
    model: Any,
    samples: Sequence[CVSample],
    use_clahe: bool,
) -> Dict[str, Any]:
    prep = ImagePreprocessor(PreprocessConfig(use_clahe=use_clahe))
    tf = get_patchcore_transforms(prep.config.resize_size, prep.config.crop_size)
    ds = CVImageDataset(samples, preprocessor=prep, transform=tf)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    y_true: List[int] = []
    y_scores: List[float] = []
    for batch in loader:
        preds = model.predict_batch(batch["image"])
        y_scores.extend(p.image_score for p in preds)
        y_true.extend(batch["is_anomaly"].tolist())

    res = compute_image_anomaly_metrics(y_true, y_scores)
    return {
        "image_auroc": res["image_auroc"],
        "image_pr_auc": res["image_pr_auc"],
    }


def run_classifier_ablation_suite(
    train_samples: Sequence[CVSample],
    val_samples: Sequence[CVSample],
    test_samples: Sequence[CVSample],
    domain_shift_samples: Optional[Sequence[CVSample]] = None,
    class_names: Sequence[str] = OWN_DEFECT_CLASSES,
    pretrained: bool = True,
    stage1_epochs: int = 5,
    stage2_epochs: int = 8,
    seed: int = 42,
) -> List[AblationResult]:
    """Run controlled ablations for CLAHE, augmentations, fine-tuning, and domain shift."""
    results: List[AblationResult] = []
    variants = [
        ("clahe", "clahe_on", dict(use_clahe=True, enable_aug=True, stage2=stage2_epochs)),
        ("clahe", "clahe_off", dict(use_clahe=False, enable_aug=True, stage2=stage2_epochs)),
        ("augmentations", "aug_on", dict(use_clahe=True, enable_aug=True, stage2=stage2_epochs)),
        ("augmentations", "aug_off", dict(use_clahe=True, enable_aug=False, stage2=stage2_epochs)),
        ("fine_tuning", "stage1_only_frozen", dict(use_clahe=True, enable_aug=True, stage2=0)),
        ("fine_tuning", "stage2_unfreeze_last2", dict(use_clahe=True, enable_aug=True, stage2=stage2_epochs)),
    ]

    baseline_model = None
    for group, name, opt in variants:
        cfg = ClassifierTrainConfig(
            num_classes=len(class_names),
            class_names=tuple(class_names),
            pretrained=pretrained,
            stage1_epochs=stage1_epochs,
            stage2_epochs=opt["stage2"],
            enable_augmentations=opt["enable_aug"],
            seed=seed,
            run_name=f"ablation_{group}_{name}",
        )
        prep_cfg = PreprocessConfig(use_clahe=opt["use_clahe"])
        out = train_efficientnet_classifier(
            train_samples=train_samples,
            val_samples=val_samples,
            config=cfg,
            preprocess_config=prep_cfg,
        )
        metrics = _eval_classifier_on_samples(
            out["model"],
            test_samples,
            use_clahe=opt["use_clahe"],
            class_names=class_names,
        )
        results.append(
            AblationResult(
                experiment_group=group,
                variant=name,
                metrics={"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]},
            )
        )
        if group == "fine_tuning" and name == "stage2_unfreeze_last2":
            baseline_model = out["model"]

    if domain_shift_samples and baseline_model is not None:
        in_domain = _eval_classifier_on_samples(
            baseline_model, test_samples, use_clahe=True, class_names=class_names
        )
        shifted = _eval_classifier_on_samples(
            baseline_model, domain_shift_samples, use_clahe=True, class_names=class_names
        )
        results.append(
            AblationResult(
                experiment_group="domain_shift",
                variant="in_domain_vs_shifted",
                metrics={
                    "in_domain_macro_f1": in_domain["macro_f1"],
                    "shifted_macro_f1": shifted["macro_f1"],
                    "macro_f1_drop": in_domain["macro_f1"] - shifted["macro_f1"],
                },
            )
        )

    return results


def run_patchcore_coreset_ablation(
    train_samples: Sequence[CVSample],
    val_samples: Sequence[CVSample],
    test_samples: Sequence[CVSample],
    coreset_ratios: Sequence[float] = (0.01, 0.05, 0.10),
    clahe_options: Sequence[bool] = (True, False),
    pretrained: bool = True,
    seed: int = 42,
) -> List[AblationResult]:
    """Compare PatchCore coreset ratios (1%, 5%, 10%) and CLAHE settings."""
    results: List[AblationResult] = []
    for use_clahe in clahe_options:
        for ratio in coreset_ratios:
            cfg = PatchCoreConfig(
                pretrained=pretrained,
                coreset_ratio=ratio,
                seed=seed,
            )
            prep_cfg = PreprocessConfig(use_clahe=use_clahe)
            out = train_patchcore(
                train_samples=train_samples,
                val_samples=val_samples,
                config=cfg,
                preprocess_config=prep_cfg,
            )
            metrics = _eval_patchcore_on_samples(out["model"], test_samples, use_clahe=use_clahe)
            metrics["coreset_patches"] = out["fit_stats"]["coreset_patches"]
            results.append(
                AblationResult(
                    experiment_group="patchcore_coreset_clahe",
                    variant=f"clahe={use_clahe}_coreset={ratio:.2f}",
                    metrics=metrics,
                )
            )
    return results


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)
        ]
        return "\n".join([header, sep, *rows])


def export_ablation_report(
    results: Sequence[AblationResult],
    output_dir: str | Path = "artifacts/cv/ablations",
    stem: str = "ablation_summary",
) -> Dict[str, Path]:
    """Export ablation results as CSV, JSON, and Markdown table."""
    out = resolve_repo_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for r in results:
        row = {"experiment_group": r.experiment_group, "variant": r.variant, "notes": r.notes}
        row.update(r.metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = out / f"{stem}.csv"
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    md_path.write_text(_df_to_markdown(df), encoding="utf-8")
    return {"csv": csv_path, "json": json_path, "markdown": md_path}
