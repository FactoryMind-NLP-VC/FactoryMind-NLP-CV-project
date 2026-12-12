"""Track B: Supervised EfficientNet-B0 Defect Classifier."""

from backend.cv.classifier.model import (
    build_efficientnet_b0,
    freeze_backbone_for_stage1,
    get_target_gradcam_layer,
    unfreeze_last_two_blocks_for_stage2,
)
from backend.cv.classifier.tracking import ExperimentTracker
try:
    from backend.cv.classifier.train import (
        ClassifierTrainConfig,
        compute_class_weights,
        load_classifier_checkpoint,
        save_classifier_checkpoint,
        train_efficientnet_classifier,
    )
except ImportError:
    pass

__all__ = [
    "ClassifierTrainConfig",
    "ExperimentTracker",
    "build_efficientnet_b0",
    "compute_class_weights",
    "freeze_backbone_for_stage1",
    "get_target_gradcam_layer",
    "load_classifier_checkpoint",
    "save_classifier_checkpoint",
    "train_efficientnet_classifier",
    "unfreeze_last_two_blocks_for_stage2",
]
