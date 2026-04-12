from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .constants import IGNORE_INDEX, NUM_CLASSES, RAW_TO_TRAIN
from .utils import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def discover_samples(split_dir: str | Path) -> list[dict[str, Path]]:
    split_path = Path(split_dir)
    image_dir = split_path / "Color_Images"
    mask_dir = split_path / "Segmentation"
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    image_paths = sorted(image_dir.glob("*.png"))
    samples: list[dict[str, Path]] = []
    for image_path in image_paths:
        mask_path = mask_dir / image_path.name
        samples.append(
            {
                "name": image_path.stem,
                "image_path": image_path,
                "mask_path": mask_path if mask_path.exists() else None,
            }
        )
    if not samples:
        raise RuntimeError(f"No images found under {image_dir}")
    return samples


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_raw_mask(path: str | Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    if mask.ndim != 2:
        raise ValueError(f"Expected a single-channel mask but received shape {mask.shape} for {path}")
    return mask.astype(np.int64)


def encode_mask(mask: np.ndarray) -> np.ndarray:
    encoded = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    for raw_id, train_id in RAW_TO_TRAIN.items():
        encoded[mask == raw_id] = train_id
    unknown_values = np.unique(mask[encoded == IGNORE_INDEX])
    if len(unknown_values) > 0:
        raise ValueError(f"Unknown raw mask ids detected: {unknown_values.tolist()}")
    return encoded


def decode_mask(mask: np.ndarray) -> np.ndarray:
    decoded = np.zeros(mask.shape, dtype=np.uint16)
    for raw_id, train_id in RAW_TO_TRAIN.items():
        decoded[mask == train_id] = raw_id
    return decoded


def build_train_augmentations(image_size: tuple[int, int]) -> A.Compose:
    height, width = image_size
    return A.Compose(
        [
            A.PadIfNeeded(
                min_height=height,
                min_width=width,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=IGNORE_INDEX,
            ),
            A.RandomCrop(
                height=height,
                width=width,
                pad_if_needed=True,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=IGNORE_INDEX,
            ),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-10, 10),
                shear=(-3, 3),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=IGNORE_INDEX,
                p=0.55,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.18,
                contrast_limit=0.18,
                p=0.4,
            ),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.15),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(transpose_mask=False),
        ]
    )


def build_eval_augmentations() -> A.Compose:
    return A.Compose(
        [
            A.PadIfNeeded(
                min_height=None,
                min_width=None,
                pad_height_divisor=32,
                pad_width_divisor=32,
                position="top_left",
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=IGNORE_INDEX,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(transpose_mask=False),
        ]
    )


class SegmentationDataset(Dataset):
    def __init__(
        self,
        split_dir: str | Path,
        augment: A.Compose,
        limit: int | None = None,
        with_masks: bool = True,
    ) -> None:
        self.samples = discover_samples(split_dir)
        if limit is not None:
            self.samples = self.samples[:limit]
        self.augment = augment
        self.with_masks = with_masks

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | tuple[int, int]]:
        sample = self.samples[index]
        image = read_rgb(sample["image_path"])
        height, width = image.shape[:2]

        payload: dict[str, np.ndarray] = {"image": image}
        if self.with_masks and sample["mask_path"] is not None:
            mask = encode_mask(read_raw_mask(sample["mask_path"]))
            payload["mask"] = mask

        transformed = self.augment(**payload)

        item: dict[str, torch.Tensor | str | tuple[int, int]] = {
            "image": transformed["image"].float(),
            "name": sample["name"],
            "original_size": (height, width),
        }
        if "mask" in transformed:
            item["mask"] = transformed["mask"].long()
        return item


def compute_class_pixel_counts(mask_paths: Iterable[Path]) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for mask_path in mask_paths:
        raw_mask = read_raw_mask(mask_path)
        encoded = encode_mask(raw_mask)
        valid = encoded != IGNORE_INDEX
        if not np.any(valid):
            continue
        bincount = np.bincount(encoded[valid].ravel(), minlength=NUM_CLASSES)
        counts += bincount.astype(np.int64)
    return counts


def build_class_weights(mask_paths: Iterable[Path], power: float = 0.35) -> torch.Tensor:
    counts = compute_class_pixel_counts(mask_paths).astype(np.float64)
    counts = np.clip(counts, a_min=1.0, a_max=None)
    frequencies = counts / counts.sum()
    weights = 1.0 / np.power(frequencies, power)
    weights = weights / weights.mean()
    weights = np.clip(weights, a_min=0.4, a_max=10.0)
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(samples: list[dict[str, Path | None]]) -> WeightedRandomSampler:
    presence_counter: Counter[int] = Counter()
    sample_classes: list[list[int]] = []
    for sample in samples:
        mask_path = sample["mask_path"]
        if mask_path is None:
            sample_classes.append(list(range(NUM_CLASSES)))
            continue
        raw_mask = read_raw_mask(mask_path)
        present_raw = np.unique(raw_mask).tolist()
        present_classes = sorted({RAW_TO_TRAIN[int(raw_id)] for raw_id in present_raw if int(raw_id) in RAW_TO_TRAIN})
        sample_classes.append(present_classes)
        presence_counter.update(present_classes)

    sample_weights = []
    for present_classes in sample_classes:
        if not present_classes:
            sample_weights.append(1.0)
            continue
        rarity_scores = [1.0 / np.sqrt(max(1, presence_counter[class_id])) for class_id in present_classes]
        sample_weights.append(float(max(rarity_scores)))

    weights = torch.as_tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def create_dataloaders(config: dict) -> tuple[DataLoader, DataLoader, torch.Tensor | None]:
    data_cfg = config["data"]
    train_dataset = SegmentationDataset(
        split_dir=data_cfg["train_dir"],
        augment=build_train_augmentations(tuple(data_cfg["image_size"])),
        limit=data_cfg.get("train_limit"),
        with_masks=True,
    )
    val_dataset = SegmentationDataset(
        split_dir=data_cfg["val_dir"],
        augment=build_eval_augmentations(),
        limit=data_cfg.get("val_limit"),
        with_masks=True,
    )

    sampler = None
    shuffle = True
    if data_cfg.get("use_weighted_sampler", False):
        sampler = build_weighted_sampler(train_dataset.samples)
        shuffle = False

    generator = torch.Generator()
    generator.manual_seed(int(config["system"]["seed"]))

    num_workers = int(data_cfg.get("num_workers", 0))
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    class_weights = None
    if config["loss"].get("use_class_weights", True):
        mask_paths = [sample["mask_path"] for sample in train_dataset.samples if sample["mask_path"] is not None]
        class_weights = build_class_weights(mask_paths, power=float(config["loss"].get("class_weight_power", 0.35)))

    return train_loader, val_loader, class_weights
