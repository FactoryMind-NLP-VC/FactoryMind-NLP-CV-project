"""End-to-end tests for Classical baseline, PatchCore, EfficientNet-B0, Eval metrics, Viz & Evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.contracts import EvidenceItem
from backend.cv.classical.baseline import (
    ClassicalAnomalyDetector,
    ClassicalDefectClassifier,
)
from backend.cv.classifier.model import (
    build_efficientnet_b0,
    freeze_backbone_for_stage1,
    unfreeze_last_two_blocks_for_stage2,
)
from backend.cv.classifier.train import ClassifierTrainConfig, train_efficientnet_classifier
from backend.cv.datasets.base import CVSample
from backend.cv.eval.metrics import (
    benchmark_cpu_latency,
    compute_classification_metrics,
    compute_image_anomaly_metrics,
    compute_per_class_recall_at_fpr,
    compute_pixel_auroc,
    compute_pixel_pro,
)
from backend.cv.inference import (
    CVInspectorService,
    build_image_evidence,
    compute_threshold_tradeoff,
    load_image_evidence_history,
    save_image_evidence,
)
from backend.cv.patchcore.model import PatchCoreConfig, PatchCoreModel
from backend.cv.patchcore.train import train_patchcore
from backend.cv.viz.embeddings import plot_embeddings_2d
from backend.cv.viz.gradcam import EfficientNetGradCAM
from backend.cv.viz.plots import (
    plot_confusion_matrix,
    plot_error_gallery,
    plot_pixel_localization_panel,
    plot_roc_pr_curves,
)


def _make_sample_files(tmp_path: Path, n_per_class: int = 3) -> list[CVSample]:
    rng = np.random.default_rng(7)
    classes = ["normal", "cap_tilted", "dent"]
    samples: list[CVSample] = []
    for idx, cls_name in enumerate(classes):
        for k in range(n_per_class):
            arr = rng.integers(90, 140, size=(128, 128, 3), dtype=np.uint8)
            if idx == 1:
                arr[:40, :, 0] = 240
            elif idx == 2:
                arr[40:90, 40:90, 2] = 240
            p = tmp_path / cls_name / f"{cls_name}_{k}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(p)
            samples.append(
                CVSample(
                    image_path=p,
                    label=cls_name,
                    label_idx=idx,
                    is_anomaly=(idx != 0),
                    split="train",
                    dataset_id="own_photos",
                    category="packaging",
                )
            )
    return samples


def test_classical_baselines_fit_and_predict():
    rng = np.random.default_rng(12)
    imgs_normal = [rng.integers(100, 130, (64, 64, 3), dtype=np.uint8) for _ in range(6)]
    imgs_defect = [rng.integers(20, 240, (64, 64, 3), dtype=np.uint8) for _ in range(6)]

    clf = ClassicalDefectClassifier().fit(imgs_normal + imgs_defect, [0] * 6 + [1] * 6, ["normal", "dent"])
    preds = clf.predict(imgs_normal[:2] + imgs_defect[:2])
    assert len(preds) == 4

    det = ClassicalAnomalyDetector().fit(imgs_normal)
    scores = det.score_samples(imgs_normal[:2] + imgs_defect[:2])
    assert len(scores) == 4


def test_patchcore_fit_score_threshold_and_reload(tmp_path: Path):
    samples = _make_sample_files(tmp_path, n_per_class=2)
    normal_train = [s for s in samples if not s.is_anomaly]

    res = train_patchcore(
        train_samples=normal_train,
        val_samples=samples,
        config=PatchCoreConfig(pretrained=False, coreset_ratio=0.05, seed=42),
        batch_size=2,
        save_dir=tmp_path / "pc_ckpt",
    )
    model: PatchCoreModel = res["model"]
    assert res["fit_stats"]["coreset_patches"] >= 1
    assert res["val_stats"]["threshold"] > 0.0

    # Ensure PatchCore refuses anomalous samples inside fit()
    with pytest.raises(AssertionError):
        model.fit([{"image": torch.zeros(2, 3, 224, 224), "is_anomaly": torch.tensor([0, 1])}])

    reloaded = PatchCoreModel.load(tmp_path / "pc_ckpt", pretrained=False)
    preds = reloaded.predict_batch(torch.randn(2, 3, 224, 224))
    assert len(preds) == 2
    assert preds[0].anomaly_map.shape == (224, 224)


def test_efficientnet_two_stage_and_gradcam(tmp_path: Path):
    model, _ = build_efficientnet_b0(num_classes=3, pretrained=False)
    n_stage1 = freeze_backbone_for_stage1(model)
    n_stage2 = unfreeze_last_two_blocks_for_stage2(model)
    assert 0 < n_stage1 < n_stage2

    samples = _make_sample_files(tmp_path, n_per_class=2)
    cfg = ClassifierTrainConfig(
        num_classes=3,
        class_names=("normal", "cap_tilted", "dent"),
        pretrained=False,
        batch_size=2,
        stage1_epochs=1,
        stage2_epochs=1,
        run_name="test_effnet",
    )
    out = train_efficientnet_classifier(
        train_samples=samples,
        val_samples=samples,
        config=cfg,
        save_dir=tmp_path / "eff_ckpt",
    )
    assert len(out["history"]) == 2
    assert (tmp_path / "eff_ckpt" / "efficientnet_b0.pt").exists()

    with EfficientNetGradCAM(out["model"]) as cam:
        heatmap, cls_idx, conf = cam.generate(torch.randn(1, 3, 224, 224))
    assert heatmap.shape == (224, 224)
    assert 0 <= cls_idx < 3
    assert 0.0 <= conf <= 1.0


def test_eval_metrics_viz_and_typed_evidence(tmp_path: Path):
    y_true = [0, 0, 0, 1, 1, 1]
    y_score = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    img_metrics = compute_image_anomaly_metrics(y_true, y_score)
    assert img_metrics["image_auroc"] == pytest.approx(1.0)
    assert img_metrics["image_pr_auc"] == pytest.approx(1.0)

    gt_masks = np.zeros((2, 32, 32), dtype=np.uint8)
    gt_masks[1, 8:20, 8:20] = 1
    pred_maps = np.random.default_rng(1).uniform(0.0, 0.2, size=(2, 32, 32)).astype(np.float32)
    pred_maps[1, 8:20, 8:20] = 0.9
    assert compute_pixel_auroc(gt_masks, pred_maps) > 0.95
    assert compute_pixel_pro(gt_masks, pred_maps) > 0.85

    cls_res = compute_classification_metrics([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], ["normal", "dent", "low_fill"])
    assert cls_res["macro_f1"] == pytest.approx(1.0)
    assert cls_res["meets_target_macro_f1"] is True

    rec_fpr = compute_per_class_recall_at_fpr(
        [0, 0, 0, 1, 1, 2, 2],
        [0.1, 0.2, 0.25, 0.8, 0.9, 0.6, 0.7],
        class_names=["normal", "dent", "low_fill"],
        target_fpr=0.1,
    )
    assert rec_fpr["per_class_recall"]["dent"] == pytest.approx(1.0)

    lat = benchmark_cpu_latency(lambda x: x * 2, np.ones((224, 224)), warmup_runs=1, timed_runs=3)
    assert lat["mean_ms"] >= 0.0

    # Smoke test visualizations
    rgb = np.full((224, 224, 3), 120, dtype=np.uint8)
    plot_pixel_localization_panel(rgb, np.zeros((224, 224)), output_path=tmp_path / "loc.png")
    plot_roc_pr_curves({"PatchCore": img_metrics}, output_path=tmp_path / "roc.png")
    plot_confusion_matrix(cls_res["confusion_matrix"], cls_res["class_names"], output_path=tmp_path / "cm.png")
    plot_embeddings_2d(np.random.default_rng(3).normal(size=(10, 16)), ["a"] * 5 + ["b"] * 5, method="tsne", output_path=tmp_path / "emb.png")
    plot_error_gallery([rgb, rgb], ["normal", "dent"], ["normal", "normal"], output_path=tmp_path / "err.png")
    assert (tmp_path / "loc.png").exists() and (tmp_path / "err.png").exists()

    # Service + typed EvidenceItem persistence
    service = CVInspectorService(patchcore_dir=None, classifier_dir=None)
    insp = service.inspect_image(rgb, filename="cap_01.png", threshold_override=0.4)
    ev = build_image_evidence(
        insp,
        tenant_id="tenant_demo",
        asset_id="CAP-01",
        batch_id="BATCH-205",
        operator_id="op_1",
        corrected_label="cap_tilted",
    )
    assert isinstance(ev, EvidenceItem)
    assert ev.type == "image"
    assert ev.metadata["operator_corrected"] is True

    store_file = save_image_evidence(ev, store_path=tmp_path / "evidence.jsonl")
    loaded = load_image_evidence_history(store_file)
    assert len(loaded) == 1 and loaded[0].evidence_id == ev.evidence_id

    trade = compute_threshold_tradeoff(y_true, y_score, threshold=0.5)
    assert trade["precision"] == pytest.approx(1.0)
    assert trade["recall"] == pytest.approx(1.0)


def test_ablation_suite_smoke_and_export(tmp_path: Path):
    from backend.cv.eval.ablations import (
        export_ablation_report,
        run_classifier_ablation_suite,
        run_patchcore_coreset_ablation,
    )

    samples = _make_sample_files(tmp_path, n_per_class=2)
    cls_res = run_classifier_ablation_suite(
        train_samples=samples,
        val_samples=samples,
        test_samples=samples,
        domain_shift_samples=samples,
        class_names=("normal", "cap_tilted", "dent"),
        pretrained=False,
        stage1_epochs=1,
        stage2_epochs=1,
        seed=42,
    )
    assert len(cls_res) == 7

    normal_train = [s for s in samples if not s.is_anomaly]
    pc_res = run_patchcore_coreset_ablation(
        train_samples=normal_train,
        val_samples=samples,
        test_samples=samples,
        coreset_ratios=(0.01, 0.05),
        clahe_options=(True,),
        pretrained=False,
        seed=42,
    )
    assert len(pc_res) == 2

    exported = export_ablation_report(cls_res + pc_res, output_dir=tmp_path / "ablations")
    assert exported["csv"].exists()
    assert exported["json"].exists()
    assert exported["markdown"].exists()
