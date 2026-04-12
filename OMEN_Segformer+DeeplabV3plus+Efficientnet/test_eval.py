"""
test_eval.py - Evaluate the best model on the test set.

Computes per-class IoU, mean IoU (mIoU), and pixel accuracy on
dataset/test/ using the best checkpoint from training.
"""
import os
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

import config
from model_factory import build_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ---- Paths ----
TEST_IMG_DIR = "dataset/test/Color_Images"
TEST_MASK_DIR = "dataset/test/Segmentation"

CLASS_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 27: 4, 39: 5}
CLASS_NAMES = {0: "Class 0", 1: "Class 1", 2: "Class 2", 3: "Class 3", 4: "Class 4 (27)", 5: "Class 5 (39)"}


def load_model():
    model = build_model()
    ckpt = config.CHECKPOINT_PATH
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}. Run train_best.py first.")
    model.load_state_dict(torch.load(ckpt, map_location=config.DEVICE))
    model.to(config.DEVICE)
    model.eval()
    return model


def preprocess(img_path):
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Could not read: {img_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (config.IMG_SIZE, config.IMG_SIZE))
    image = image.astype(np.float32) / 255.0
    image = (image - np.array(config.PIXEL_MEAN)) / np.array(config.PIXEL_STD)
    image = image.transpose(2, 0, 1)  # HWC -> CHW
    return torch.tensor(image, dtype=torch.float32).unsqueeze(0)


def load_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read: {mask_path}")
    mask = cv2.resize(mask, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    mapped = np.zeros_like(mask, dtype=np.uint8)
    for src, dst in CLASS_MAP.items():
        mapped[mask == src] = dst
    return mapped


def main():
    device = config.DEVICE
    print(f"Device: {device}")
    print(f"Checkpoint: {config.CHECKPOINT_PATH}")
    print(f"Test images: {TEST_IMG_DIR}")
    print(f"Test masks:  {TEST_MASK_DIR}\n")

    model = load_model()
    images = sorted(os.listdir(TEST_IMG_DIR))
    print(f"Evaluating {len(images)} test images...\n")

    # Accumulators for global per-class IoU
    intersection = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    union = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    correct_pixels = 0
    total_pixels = 0

    with torch.no_grad():
        for img_name in tqdm(images, desc="Testing"):
            img_path = os.path.join(TEST_IMG_DIR, img_name)
            mask_path = os.path.join(TEST_MASK_DIR, img_name)

            img_tensor = preprocess(img_path).to(device)
            gt_mask = load_mask(mask_path)

            pred = model(img_tensor)
            pred = torch.argmax(pred, dim=1).squeeze().cpu().numpy()

            # Accumulate per-class intersection and union
            for c in range(config.NUM_CLASSES):
                p = pred == c
                t = gt_mask == c
                intersection[c] += np.logical_and(p, t).sum()
                union[c] += np.logical_or(p, t).sum()

            # Pixel accuracy
            correct_pixels += (pred == gt_mask).sum()
            total_pixels += gt_mask.size

    # Compute per-class IoU
    per_class_iou = []
    print(f"\n{'='*50}")
    print(f"{'Class':<20} {'IoU':>10}")
    print(f"{'-'*50}")
    for c in range(config.NUM_CLASSES):
        if union[c] > 0:
            iou = intersection[c] / union[c]
        else:
            iou = float("nan")
        per_class_iou.append(iou)
        iou_str = f"{iou:.4f}" if not np.isnan(iou) else "N/A"
        print(f"{CLASS_NAMES.get(c, f'Class {c}'):<20} {iou_str:>10}")

    valid_ious = [v for v in per_class_iou if not np.isnan(v)]
    miou = float(np.mean(valid_ious)) if valid_ious else 0.0
    acc = correct_pixels / total_pixels

    print(f"{'-'*50}")
    print(f"{'Mean IoU (mIoU)':<20} {miou:>10.4f}")
    print(f"{'Pixel Accuracy':<20} {acc:>10.4f}")
    print(f"{'='*50}")
    print(f"\nTest mIoU: {miou:.4f} | Pixel Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
