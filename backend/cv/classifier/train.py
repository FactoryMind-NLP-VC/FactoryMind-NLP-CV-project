"""Track B: Two-stage EfficientNet-B0 training recipe with class-weighted loss & macro-F1 early stopping."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from backend.cv.augment import (
    AugmentConfig,
    get_classifier_eval_transforms,
    get_classifier_train_transforms,
)
from backend.cv.classifier.model import (
    build_efficientnet_b0,
    freeze_backbone_for_stage1,
    unfreeze_last_two_blocks_for_stage2,
)
from backend.cv.classifier.tracking import ExperimentTracker
from backend.cv.config import OWN_DEFECT_CLASSES, set_seed
from backend.cv.datasets.base import CVImageDataset, CVSample
from backend.cv.preprocess import ImagePreprocessor, PreprocessConfig


@dataclass
class ClassifierTrainConfig:
    num_classes: int = len(OWN_DEFECT_CLASSES)
    class_names: Tuple[str, ...] = OWN_DEFECT_CLASSES
    pretrained: bool = True
    batch_size: int = 16
    stage1_epochs: int = 8  # 5-10 epochs
    stage1_lr: float = 1e-3
    stage2_epochs: int = 15
    stage2_lr: float = 5e-5  # 1e-4 to 1e-5
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    early_stopping_patience: int = 5
    orientation_sensitive: bool = False
    enable_augmentations: bool = True
    seed: int = 42
    device: str = "cpu"
    use_mlflow: bool = False
    use_wandb: bool = False
    run_name: Optional[str] = None


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights for CrossEntropyLoss."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.ones(num_classes, dtype=np.float32)
    nonzero = counts > 0
    n_present = int(np.sum(nonzero))
    if n_present > 0 and total > 0:
        weights[nonzero] = (total / (n_present * counts[nonzero])).astype(np.float32)
        weights[~nonzero] = 0.0
    return torch.tensor(weights, dtype=torch.float32)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            imgs = batch["image"].to(device)
            targets = batch["label"].to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(imgs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            bsz = int(targets.shape[0])
            total_loss += float(loss.item()) * bsz
            total_samples += bsz
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(targets.detach().cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, macro_f1, y_true, y_pred


def save_classifier_checkpoint(
    model: nn.Module,
    output_dir: str | Path,
    class_names: Sequence[str],
    config: ClassifierTrainConfig,
    metrics: Dict[str, Any],
    backend_kind: str = "timm",
) -> Path:
    """Save trained EfficientNet-B0 weights and metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "efficientnet_b0.pt")
    meta = {
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "backend": backend_kind,
        "seed": int(config.seed),
        "metrics": metrics,
    }
    (out / "classifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_classifier_checkpoint(
    model_dir: str | Path,
    device: str = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load saved EfficientNet-B0 checkpoint and metadata."""
    src = Path(model_dir)
    meta = json.loads((src / "classifier_meta.json").read_text(encoding="utf-8"))
    model, _ = build_efficientnet_b0(num_classes=meta["num_classes"], pretrained=False)
    state = torch.load(src / "efficientnet_b0.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, meta


def train_efficientnet_classifier(
    train_samples: Sequence[CVSample],
    val_samples: Sequence[CVSample],
    config: Optional[ClassifierTrainConfig] = None,
    preprocess_config: Optional[PreprocessConfig] = None,
    augment_config: Optional[AugmentConfig] = None,
    save_dir: Optional[str | Path] = None,
    train_loader_override: Optional[DataLoader] = None,
    val_loader_override: Optional[DataLoader] = None,
) -> Dict[str, Any]:
    """Execute Stage 1 (frozen head) + Stage 2 (unfreeze blocks[-2:]) EfficientNet-B0 training."""
    cfg = config or ClassifierTrainConfig()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    if train_loader_override is None or val_loader_override is None:
        prep = ImagePreprocessor(preprocess_config or PreprocessConfig())
        aug_cfg = augment_config or AugmentConfig(
            resize_size=prep.config.resize_size,
            crop_size=prep.config.crop_size,
            orientation_sensitive=cfg.orientation_sensitive,
        )
        train_tf = get_classifier_train_transforms(
            config=aug_cfg,
            enable_augmentations=cfg.enable_augmentations,
        )
        eval_tf = get_classifier_eval_transforms(
            resize_size=prep.config.resize_size,
            crop_size=prep.config.crop_size,
        )
        train_ds = CVImageDataset(train_samples, preprocessor=prep, transform=train_tf)
        val_ds = CVImageDataset(val_samples, preprocessor=prep, transform=eval_tf)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
        train_labels = [s.label_idx for s in train_samples]
    else:
        train_loader = train_loader_override
        val_loader = val_loader_override
        train_labels = [s.label_idx for s in train_samples] if train_samples else []

    if train_labels:
        class_weights = compute_class_weights(train_labels, cfg.num_classes).to(device)
    else:
        class_weights = torch.ones(cfg.num_classes, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    model, backend_kind = build_efficientnet_b0(
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
    )
    model = model.to(device)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    with ExperimentTracker(
        experiment_name="factorymind_cv_classifier",
        run_name=cfg.run_name,
        use_mlflow=cfg.use_mlflow,
        use_wandb=cfg.use_wandb,
    ) as tracker:
        tracker.log_params(cfg)
        global_step = 0

        # ---- Stage 1: Freeze backbone, train head with AdamW(lr=1e-3) ----
        stage1_trainable = freeze_backbone_for_stage1(model)
        opt1 = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.stage1_lr,
            weight_decay=cfg.weight_decay,
        )
        for epoch in range(1, cfg.stage1_epochs + 1):
            global_step += 1
            tr_loss, tr_f1, _, _ = _run_epoch(model, train_loader, criterion, device, opt1)
            va_loss, va_f1, _, _ = _run_epoch(model, val_loader, criterion, device, None)
            row = {
                "stage": 1,
                "epoch": global_step,
                "train_loss": tr_loss,
                "train_macro_f1": tr_f1,
                "val_loss": va_loss,
                "val_macro_f1": va_f1,
                "lr": opt1.param_groups[0]["lr"],
            }
            history.append(row)
            tracker.log_metrics(
                {
                    "train_loss": tr_loss,
                    "train_macro_f1": tr_f1,
                    "val_loss": va_loss,
                    "val_macro_f1": va_f1,
                },
                step=global_step,
            )
            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = global_step

        # ---- Stage 2: Unfreeze model.blocks[-2:], fine-tune with AdamW + CosineAnnealingLR ----
        stage2_trainable = unfreeze_last_two_blocks_for_stage2(model)
        opt2 = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.stage2_lr,
            weight_decay=cfg.weight_decay,
        )
        scheduler = CosineAnnealingLR(opt2, T_max=max(1, cfg.stage2_epochs))
        patience_counter = 0

        for epoch in range(1, cfg.stage2_epochs + 1):
            global_step += 1
            tr_loss, tr_f1, _, _ = _run_epoch(model, train_loader, criterion, device, opt2)
            va_loss, va_f1, _, _ = _run_epoch(model, val_loader, criterion, device, None)
            scheduler.step()

            row = {
                "stage": 2,
                "epoch": global_step,
                "train_loss": tr_loss,
                "train_macro_f1": tr_f1,
                "val_loss": va_loss,
                "val_macro_f1": va_f1,
                "lr": opt2.param_groups[0]["lr"],
            }
            history.append(row)
            tracker.log_metrics(
                {
                    "train_loss": tr_loss,
                    "train_macro_f1": tr_f1,
                    "val_loss": va_loss,
                    "val_macro_f1": va_f1,
                },
                step=global_step,
            )

            if va_f1 > best_val_f1 + 1e-5:
                best_val_f1 = va_f1
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = global_step
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= cfg.early_stopping_patience:
                    break

        model.load_state_dict(best_state)
        model.eval()

        summary = {
            "best_val_macro_f1": float(best_val_f1),
            "best_epoch": int(best_epoch),
            "stage1_trainable_params": int(stage1_trainable),
            "stage2_trainable_params": int(stage2_trainable),
            "backend": backend_kind,
        }
        saved_dir: Optional[str] = None
        if save_dir is not None:
            saved_path = save_classifier_checkpoint(
                model=model,
                output_dir=save_dir,
                class_names=cfg.class_names,
                config=cfg,
                metrics=summary,
                backend_kind=backend_kind,
            )
            saved_dir = str(saved_path)
            tracker.log_artifact(saved_path / "efficientnet_b0.pt")

    return {
        "model": model,
        "history": history,
        "summary": summary,
        "saved_dir": saved_dir,
    }
