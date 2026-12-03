"""Shared configuration, relative path helpers, constants, and reproducibility utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

OWN_DEFECT_CLASSES: Tuple[str, ...] = (
    "normal",
    "cap_tilted",
    "label_skewed_wrinkled",
    "dent",
    "low_fill",
    "missing_seal",
)

# Alias mapping so folder names / CSV labels normalize consistently
DEFECT_CLASS_ALIASES: Dict[str, str] = {
    "good": "normal",
    "ok": "normal",
    "normal": "normal",
    "cap_tilted": "cap_tilted",
    "cap tilted": "cap_tilted",
    "tilted_cap": "cap_tilted",
    "label_skewed": "label_skewed_wrinkled",
    "label_wrinkled": "label_skewed_wrinkled",
    "label_skewed_wrinkled": "label_skewed_wrinkled",
    "label skewed/wrinkled": "label_skewed_wrinkled",
    "dent": "dent",
    "dented": "dent",
    "low_fill": "low_fill",
    "low fill": "low_fill",
    "underfill": "low_fill",
    "missing_seal": "missing_seal",
    "missing seal": "missing_seal",
    "no_seal": "missing_seal",
}

DEFECT_CLASSES: Tuple[str, ...] = OWN_DEFECT_CLASSES

# VisA packaging-relevant categories + PCB
VISA_PACKAGING_CATEGORIES: Tuple[str, ...] = (
    "capsules",
    "pipe_fryum",
    "chewinggum",
    "macaroni1",
    "macaroni2",
)
VISA_PCB_CATEGORIES: Tuple[str, ...] = ("pcb1", "pcb2", "pcb3", "pcb4")

# Friendly category aliases -> canonical VisA folder names
VISA_CATEGORY_ALIASES: Dict[str, List[str]] = {
    "capsules": ["capsules"],
    "pipe fryum": ["pipe_fryum"],
    "pipe_fryum": ["pipe_fryum"],
    "chewing gum": ["chewinggum"],
    "chewinggum": ["chewinggum"],
    "macaroni": ["macaroni1", "macaroni2", "macaroni"],
    "macaroni1": ["macaroni1"],
    "macaroni2": ["macaroni2"],
    "pcb": ["pcb1", "pcb2", "pcb3", "pcb4", "pcb"],
    "pcb1": ["pcb1"],
    "pcb2": ["pcb2"],
    "pcb3": ["pcb3"],
    "pcb4": ["pcb4"],
}


def get_project_root() -> Path:
    """Resolve repository root cleanly regardless of current working directory or drive letter."""
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (get_project_root() / p).resolve()


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass
class CVConfig:
    """Centralized relative-path and hyperparameter configuration for Member 1 CV pipelines."""

    seed: int = 42
    resize_size: int = 256
    crop_size: int = 224
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    license_manifest_path: Path = field(
        default_factory=lambda: Path("sample_data/license_manifest.csv")
    )
    data_root: Path = field(default_factory=lambda: Path("data/raw"))
    artifacts_root: Path = field(default_factory=lambda: Path("artifacts/cv"))
    models_root: Path = field(default_factory=lambda: Path("models/cv"))
    evidence_store_path: Path = field(
        default_factory=lambda: Path("artifacts/cv/evidence/operator_corrections.jsonl")
    )
    target_macro_f1: float = 0.80

    def resolve(self, rel_or_abs: str | Path) -> Path:
        return resolve_repo_path(rel_or_abs)
