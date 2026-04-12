from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

import segmentation_models_pytorch as smp

from .constants import IGNORE_INDEX


class MulticlassFocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        per_pixel_ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            ignore_index=self.ignore_index,
        )
        valid_mask = targets != self.ignore_index
        if not torch.any(valid_mask):
            return logits.sum() * 0.0

        per_pixel_ce = per_pixel_ce[valid_mask]
        pt = torch.exp(-per_pixel_ce)
        focal = ((1.0 - pt) ** self.gamma) * per_pixel_ce
        return focal.mean()


class HybridSegmentationLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        class_weights: torch.Tensor | None = None,
        ce_weight: float = 1.0,
        dice_weight: float = 0.8,
        focal_weight: float = 0.3,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.class_weights = class_weights
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=IGNORE_INDEX,
            label_smoothing=label_smoothing,
        )
        self.dice = smp.losses.DiceLoss(
            mode="multiclass",
            from_logits=True,
            ignore_index=IGNORE_INDEX,
        )
        self.focal = MulticlassFocalLoss(ignore_index=IGNORE_INDEX)
        self.num_classes = num_classes

    def move_weights(self, device: torch.device) -> None:
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(device)
            self.cross_entropy.weight = self.class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.contiguous()
        targets = targets.contiguous()
        total = torch.zeros((), device=logits.device, dtype=logits.dtype)
        if self.ce_weight > 0:
            total = total + self.ce_weight * self.cross_entropy(logits, targets)
        if self.dice_weight > 0:
            total = total + self.dice_weight * self.dice(logits, targets)
        if self.focal_weight > 0:
            total = total + self.focal_weight * self.focal(logits, targets)
        return total
