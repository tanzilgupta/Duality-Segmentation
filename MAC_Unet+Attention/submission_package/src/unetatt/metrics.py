from __future__ import annotations

import numpy as np
import torch

from .constants import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


def confusion_matrix_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    predictions = torch.argmax(logits, dim=1)
    valid_mask = targets != IGNORE_INDEX
    if valid_mask.sum() == 0:
        return torch.zeros((num_classes, num_classes), dtype=torch.int64)

    preds_cpu = predictions[valid_mask].detach().to("cpu")
    targets_cpu = targets[valid_mask].detach().to("cpu")
    indices = targets_cpu * num_classes + preds_cpu
    bins = torch.bincount(indices, minlength=num_classes * num_classes)
    return bins.reshape(num_classes, num_classes)


def metrics_from_confusion_matrix(confmat: torch.Tensor) -> dict[str, object]:
    confmat_np = confmat.detach().cpu().numpy().astype(np.float64)
    true_positive = np.diag(confmat_np)
    false_positive = confmat_np.sum(axis=0) - true_positive
    false_negative = confmat_np.sum(axis=1) - true_positive

    denom = true_positive + false_positive + false_negative
    class_iou = np.full_like(true_positive, fill_value=np.nan, dtype=np.float64)
    valid = denom > 0
    class_iou[valid] = true_positive[valid] / denom[valid]
    mean_iou = float(np.nanmean(class_iou))
    pixel_accuracy = float(true_positive.sum() / np.maximum(confmat_np.sum(), 1.0))
    class_accuracy = np.divide(
        true_positive,
        confmat_np.sum(axis=1),
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=confmat_np.sum(axis=1) > 0,
    )

    return {
        "mean_iou": mean_iou,
        "pixel_accuracy": pixel_accuracy,
        "class_iou": {name: float(class_iou[idx]) for idx, name in enumerate(CLASS_NAMES)},
        "class_accuracy": {name: float(class_accuracy[idx]) for idx, name in enumerate(CLASS_NAMES)},
    }
