import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

# CLASS MAP
CLASS_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    27: 4,
    39: 5
}

class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Normalize
        image = image.astype(np.float32) / 255.0

        # ImageNet normalization 
        image = (image - np.array([0.485, 0.456, 0.406])) / \
        np.array([0.229, 0.224, 0.225])

        # Load mask
        mask = cv2.imread(mask_path, 0)

        # Resize
        image = cv2.resize(image, (512, 512))
        mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        # Map classes
        mask_new = np.zeros_like(mask)
        for k, v in CLASS_MAP.items():
            mask_new[mask == k] = v

        mask = mask_new.astype(np.uint8)

        # STRONG GENERALIZATION AUGMENTATION

        if np.random.rand() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        if np.random.rand() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()

        # brightness change
        if np.random.rand() > 0.5:
            factor = np.random.uniform(0.7, 1.3)
            image = np.clip(image * factor, 0, 1)

        # gaussian noise
        if np.random.rand() > 0.5:
            noise = np.random.normal(0, 0.03, image.shape)
            image = np.clip(image + noise, 0, 1)

        # slight blur
        if np.random.rand() > 0.3:
            image = cv2.GaussianBlur(image, (3, 3), 0)

        # Convert
        image = image.transpose(2, 0, 1)

        return torch.tensor(image, dtype=torch.float32), \
               torch.tensor(mask, dtype=torch.long)