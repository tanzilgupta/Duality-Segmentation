import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config

# YOUR CLASS MAP
CLASS_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    27: 4,
    39: 5,
}

class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size=config.IMG_SIZE):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.images = sorted(os.listdir(img_dir))
        self.mean = np.array(config.PIXEL_MEAN, dtype=np.float32)
        self.std = np.array(config.PIXEL_STD, dtype=np.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        # Load image
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 🔥 Normalize
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std

        # Load mask
        mask = cv2.imread(mask_path, 0)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        # Resize
        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(
            mask,
            (self.img_size, self.img_size),
            interpolation=cv2.INTER_NEAREST,
        )

        # Map classes
        mask_new = np.zeros_like(mask)
        for original_class, mapped_class in CLASS_MAP.items():
            mask_new[mask == original_class] = mapped_class

        mask = mask_new.astype(np.uint8)

        # Simple augmentation
        if np.random.rand() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        # Convert
        image = image.transpose(2, 0, 1)

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.long),
        )
