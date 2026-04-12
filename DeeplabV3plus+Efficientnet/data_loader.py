import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


CLASS_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    27: 4,
    39: 5,
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_train_transform(img_size):
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent=(-0.05, 0.05),
                scale=(0.88, 1.12),
                rotate=(-10, 10),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            ),
            A.RandomBrightnessContrast(p=0.35),
            A.GaussNoise(p=0.15),
        ]
    )


def get_val_transform(img_size):
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
        ]
    )


def parse_label_remaps(remap_args):
    remaps = {}
    for item in remap_args or []:
        try:
            source, target = item.split(":")
            remaps[int(source)] = int(target)
        except ValueError as exc:
            raise ValueError(f"Invalid remap value {item!r}. Use FROM:TO, for example 2:3.") from exc
    return remaps


def apply_label_remaps(mask, remaps):
    if not remaps:
        return mask
    remapped = mask.copy()
    for source, target in remaps.items():
        remapped[mask == source] = target
    return remapped


class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size=512, augment=False, label_remaps=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.label_remaps = label_remaps or {}
        self.images = sorted(
            name
            for name in os.listdir(img_dir)
            if os.path.isfile(os.path.join(img_dir, name))
        )
        self.transform = get_train_transform(img_size) if augment else get_val_transform(img_size)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        mask_new = np.zeros_like(mask)
        for raw_value, class_index in CLASS_MAP.items():
            mask_new[mask == raw_value] = class_index
        mask_new = apply_label_remaps(mask_new, self.label_remaps)

        transformed = self.transform(image=image, mask=mask_new.astype(np.uint8))
        image = transformed["image"].astype(np.float32) / 255.0
        mask = transformed["mask"].astype(np.int64)

        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        image = image.transpose(2, 0, 1)

        return torch.from_numpy(image).float(), torch.from_numpy(mask).long()
