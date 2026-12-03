"""Tests for VisA, MVTec AD license guard, Own Photo pHash dedup, session split & Cohen's kappa."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.cv.config import OWN_DEFECT_CLASSES
from backend.cv.datasets.labeling_guide import (
    compute_cohens_kappa,
    compute_kappa_from_csv,
    generate_kappa_template_csv,
)
from backend.cv.datasets.license_manifest import (
    load_license_manifest,
    verify_dataset_license,
)
from backend.cv.datasets.mvtec import load_mvtec_dataset
from backend.cv.datasets.own_photos import prepare_own_photo_splits
from backend.cv.datasets.phash import compute_phash, deduplicate_by_phash, hamming_distance
from backend.cv.datasets.visa import load_visa_dataset


def _save_dummy_image(path: Path, seed: int = 0, pattern: str = "solid") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(80, 180, size=(64, 64, 3), dtype=np.uint8)
    if pattern == "stripes":
        arr[::4, :, :] = 240
    elif pattern == "box":
        arr[16:48, 16:48, :] = 30
    Image.fromarray(arr).save(path)


def test_license_manifest_and_mvtec_guard(tmp_path: Path):
    manifest = load_license_manifest("sample_data/license_manifest.csv")
    assert "visa" in manifest
    assert "mvtec_ad" in manifest
    assert manifest["visa"].commercial_allowed is True
    assert manifest["mvtec_ad"].commercial_allowed is False
    assert manifest["mvtec_ad"].academic_benchmark_only is True

    with pytest.raises(PermissionError):
        verify_dataset_license("mvtec_ad", commercial_context=True)

    # Create tiny mock MVTec directory
    mvtec_root = tmp_path / "mvtec_ad"
    _save_dummy_image(mvtec_root / "bottle" / "train" / "good" / "000.png", seed=1)
    _save_dummy_image(mvtec_root / "bottle" / "test" / "broken_large" / "001.png", seed=2)
    _save_dummy_image(mvtec_root / "bottle" / "ground_truth" / "broken_large" / "001_mask.png", seed=3)

    with pytest.raises(PermissionError):
        load_mvtec_dataset(mvtec_root, academic_benchmark=False)

    train_samples = load_mvtec_dataset(mvtec_root, split="train", academic_benchmark=True)
    test_samples = load_mvtec_dataset(mvtec_root, split="test", academic_benchmark=True)
    assert len(train_samples) == 1 and not train_samples[0].is_anomaly
    assert len(test_samples) == 1 and test_samples[0].mask_path is not None


def test_visa_official_csv_normal_only_train(tmp_path: Path):
    visa_root = tmp_path / "visa"
    (visa_root / "split_csv").mkdir(parents=True)
    _save_dummy_image(visa_root / "capsules" / "Data" / "Images" / "Normal" / "000.png", seed=10)
    _save_dummy_image(visa_root / "capsules" / "Data" / "Images" / "Anomaly" / "001.png", seed=11)
    _save_dummy_image(visa_root / "capsules" / "Data" / "Masks" / "Anomaly" / "001.png", seed=12)
    _save_dummy_image(visa_root / "pcb1" / "Data" / "Images" / "Normal" / "002.png", seed=13)

    csv_path = visa_root / "split_csv" / "1cls.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "split", "label", "image", "mask"])
        w.writerow(["capsules", "train", "normal", "capsules/Data/Images/Normal/000.png", ""])
        # Even if an anomaly row existed in train, PatchCore guard excludes it
        w.writerow(["capsules", "train", "anomaly", "capsules/Data/Images/Anomaly/001.png", "capsules/Data/Masks/Anomaly/001.png"])
        w.writerow(["capsules", "test", "anomaly", "capsules/Data/Images/Anomaly/001.png", "capsules/Data/Masks/Anomaly/001.png"])
        w.writerow(["pcb1", "train", "normal", "pcb1/Data/Images/Normal/002.png", ""])

    train = load_visa_dataset(visa_root, categories=["capsules", "pcb"], split="train")
    test = load_visa_dataset(visa_root, categories=["capsules", "pcb"], split="test")
    assert len(train) == 2
    assert all(not s.is_anomaly for s in train)
    assert len(test) == 1 and test[0].is_anomaly and test[0].mask_path is not None


def test_phash_dedup_and_session_stratified_split(tmp_path: Path):
    own_root = tmp_path / "own_photos"
    sessions = [f"SESS_{i:02d}" for i in range(1, 7)]
    classes = list(OWN_DEFECT_CLASSES)

    rows = []
    for s_idx, sess in enumerate(sessions):
        for c_idx, cls_name in enumerate(classes):
            rel = f"{sess}/{cls_name}/img_{s_idx}_{c_idx}.png"
            pattern = ["solid", "stripes", "box"][(s_idx + c_idx) % 3]
            _save_dummy_image(own_root / rel, seed=s_idx * 100 + c_idx * 10, pattern=pattern)
            rows.append(
                {
                    "image_path": rel,
                    "label": cls_name,
                    "session_id": sess,
                    "lighting_condition": "led" if s_idx % 2 == 0 else "daylight",
                }
            )

    # Add an exact duplicate in SESS_01 to verify pHash deduplication drops it
    dup_rel = "SESS_01/normal/img_0_0_dup.png"
    Image.open(own_root / "SESS_01/normal/img_0_0.png").save(own_root / dup_rel)
    rows.append(
        {
            "image_path": dup_rel,
            "label": "normal",
            "session_id": "SESS_01",
            "lighting_condition": "led",
        }
    )

    meta_csv = own_root / "metadata.csv"
    with meta_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "label", "session_id", "lighting_condition"]
        )
        writer.writeheader()
        writer.writerows(rows)

    h1 = compute_phash(own_root / "SESS_01/normal/img_0_0.png")
    h2 = compute_phash(own_root / dup_rel)
    assert hamming_distance(h1, h2) == 0

    report = prepare_own_photo_splits(own_root, max_hamming_distance=4, seed=42)
    assert len(report.dedup_result.dropped_paths) >= 1
    assert sum(report.split_counts.values()) == len(report.dedup_result.kept_paths)

    # Verify zero capture-session leakage across splits
    train_sessions = {s.session_id for s in report.splits["train"]}
    val_sessions = {s.session_id for s in report.splits["val"]}
    test_sessions = {s.session_id for s in report.splits["test"]}
    assert train_sessions.isdisjoint(val_sessions)
    assert train_sessions.isdisjoint(test_sessions)
    assert val_sessions.isdisjoint(test_sessions)


def test_cohens_kappa_calculation_and_csv_template(tmp_path: Path):
    ann_a = ["normal", "cap_tilted", "dent", "low_fill", "missing_seal", "normal"]
    ann_b = ["normal", "cap_tilted", "dent", "low_fill", "cap_tilted", "normal"]
    rep = compute_cohens_kappa(ann_a, ann_b, classes=OWN_DEFECT_CLASSES)
    assert 0.70 < rep.kappa < 1.0
    assert rep.n_samples == 6

    csv_out = generate_kappa_template_csv(tmp_path / "kappa.csv", image_ids=["a.jpg", "b.jpg", "c.jpg"])
    assert csv_out.exists()
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "session_id",
                "lighting_condition",
                "annotator_1_label",
                "annotator_2_label",
                "adjudicated_label",
                "notes",
            ],
        )
        w.writeheader()
        w.writerow({"image_id": "a.jpg", "annotator_1_label": "normal", "annotator_2_label": "normal"})
        w.writerow({"image_id": "b.jpg", "annotator_1_label": "dent", "annotator_2_label": "dent"})
        w.writerow({"image_id": "c.jpg", "annotator_1_label": "low_fill", "annotator_2_label": "low_fill"})

    rep_csv = compute_kappa_from_csv(csv_out)
    assert rep_csv.kappa == pytest.approx(1.0)
