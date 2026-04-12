"""
train_best.py - Optimized training for maximum mIoU.

Key improvements over train.py:
- DeepLabV3Plus + resnet50 + ImageNet pretrained encoder
- Proper train/val split using dedicated directories
- Albumentations augmentation (train only, no augmentation on val)
- Dice + Focal Loss (better for class imbalance than Dice + CE)
- OneCycleLR scheduler with warmup + cosine decay
- Gradient clipping for stability
- AMP mixed precision on GPU
- Per-class IoU tracking
- Early stopping on val mIoU
"""
import csv
import os
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ---- Paths ----
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
METRICS_CSV = CHECKPOINT_DIR / "training_metrics_best.csv"
BEST_MODEL_PATH = Path(config.CHECKPOINT_PATH)
LAST_MODEL_PATH = Path(config.LAST_MODEL_PATH)

# ---- Class map ----
CLASS_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 27: 4, 39: 5}


# ==============================================================
#  Dataset with Albumentations
# ==============================================================
class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size=512, is_train=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.is_train = is_train
        self.images = sorted(os.listdir(img_dir))
        self.transform = self._build_transforms()

    def _build_transforms(self):
        if self.is_train:
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.Affine(
                    scale=(0.85, 1.15),
                    rotate=(-15, 15),
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.25, contrast_limit=0.25, p=0.5,
                ),
                A.HueSaturationValue(
                    hue_shift_limit=10, sat_shift_limit=25,
                    val_shift_limit=15, p=0.3,
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.1),
                A.Normalize(mean=config.PIXEL_MEAN, std=config.PIXEL_STD),
            ])
        else:
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.Normalize(mean=config.PIXEL_MEAN, std=config.PIXEL_STD),
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        transformed = self.transform(image=image, mask=mask)
        image = transformed["image"]
        mask = transformed["mask"]

        # Remap classes
        mapped = np.zeros_like(mask, dtype=np.uint8)
        for src, dst in CLASS_MAP.items():
            mapped[mask == src] = dst

        image = image.transpose(2, 0, 1)  # HWC -> CHW
        return (
            torch.from_numpy(image.copy()).float(),
            torch.from_numpy(mapped.copy()).long(),
        )


# ==============================================================
#  Metrics
# ==============================================================
def per_class_iou(preds, masks, num_classes):
    preds = torch.argmax(preds, dim=1)
    ious = []
    for c in range(num_classes):
        p = preds == c
        t = masks == c
        inter = (p & t).sum().item()
        union = (p | t).sum().item()
        ious.append(inter / union if union > 0 else float("nan"))
    return ious


def mean_iou(per_cls):
    valid = [v for v in per_cls if not np.isnan(v)]
    return float(np.mean(valid)) if valid else 0.0


def pixel_accuracy(preds, masks):
    preds = torch.argmax(preds, dim=1)
    return (preds == masks).sum().item() / masks.numel()


# ==============================================================
#  Main
# ==============================================================
def main():
    device = config.DEVICE
    use_amp = config.AMP_ENABLED and device == "cuda"

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- Data ----
    train_ds = SegDataset(
        config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR,
        config.IMG_SIZE, is_train=True,
    )
    val_ds = SegDataset(
        config.VAL_IMG_DIR, config.VAL_MASK_DIR,
        config.IMG_SIZE, is_train=False,
    )

    loader_kw = dict(num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE,
        shuffle=True, drop_last=True, **loader_kw,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE,
        shuffle=False, drop_last=False, **loader_kw,
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | "
          f"Batch: {config.BATCH_SIZE} | Device: {device} | AMP: {use_amp}")

    # ---- Model ----
    try:
        model = smp.create_model(
            arch=config.MODEL_ARCH,
            encoder_name=config.ENCODER_NAME,
            encoder_weights=config.ENCODER_WEIGHTS,
            in_channels=config.IN_CHANNELS,
            classes=config.NUM_CLASSES,
            activation=None,
        )
    except Exception as e:
        print(f"Could not download pretrained weights ({e}), falling back to random init.")
        model = smp.create_model(
            arch=config.MODEL_ARCH,
            encoder_name=config.ENCODER_NAME,
            encoder_weights=None,
            in_channels=config.IN_CHANNELS,
            classes=config.NUM_CLASSES,
            activation=None,
        )

    model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {config.MODEL_ARCH}+{config.ENCODER_NAME} | Params: {n_params:,}")

    # ---- Loss ----
    dice_loss = smp.losses.DiceLoss(mode="multiclass")
    focal_loss = smp.losses.FocalLoss(mode="multiclass")

    # ---- Optimizer + Scheduler ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.LR,
        epochs=config.EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.05, anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- State ----
    best_miou = -1.0
    best_epoch = 0
    no_improve = 0

    if METRICS_CSV.exists():
        METRICS_CSV.unlink()

    print(f"Epochs: {config.EPOCHS} | Early-stop patience: {config.EARLY_STOPPING_PATIENCE}")
    print(f"Saving best -> {BEST_MODEL_PATH} | Metrics -> {METRICS_CSV}\n")

    # ==============================================================
    for epoch in range(config.EPOCHS):
        ep = epoch + 1

        # ---- TRAIN ----
        model.train()
        t_loss = t_iou = t_acc = 0.0
        t_n = 0

        pbar = tqdm(train_loader, desc=f"Ep {ep}/{config.EPOCHS} Train")
        for imgs, masks in pbar:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                preds = model(imgs)
                loss = dice_loss(preds, masks) + focal_loss(preds, masks)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()

            with torch.no_grad():
                bi = mean_iou(per_class_iou(preds, masks, config.NUM_CLASSES))
                ba = pixel_accuracy(preds, masks)

            t_loss += loss.item(); t_iou += bi; t_acc += ba; t_n += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", miou=f"{bi:.4f}",
                             lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        t_loss /= t_n; t_iou /= t_n; t_acc /= t_n

        # ---- VAL ----
        model.eval()
        v_loss = v_iou = v_acc = 0.0
        v_n = 0
        cls_ious = [[] for _ in range(config.NUM_CLASSES)]

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Ep {ep}/{config.EPOCHS} Val  ", leave=False):
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    preds = model(imgs)
                    loss = dice_loss(preds, masks) + focal_loss(preds, masks)

                pc = per_class_iou(preds, masks, config.NUM_CLASSES)
                for c, v in enumerate(pc):
                    if not np.isnan(v):
                        cls_ious[c].append(v)
                bi = mean_iou(pc)
                ba = pixel_accuracy(preds, masks)

                v_loss += loss.item(); v_iou += bi; v_acc += ba; v_n += 1

        v_loss /= v_n; v_iou /= v_n; v_acc /= v_n

        # Per-class
        pc_means = [float(np.mean(c)) if c else float("nan") for c in cls_ious]

        # Checkpoint
        torch.save(model.state_dict(), LAST_MODEL_PATH)
        improved = v_iou > best_miou + config.EARLY_STOPPING_MIN_DELTA
        if improved:
            best_miou = v_iou; best_epoch = ep; no_improve = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
        else:
            no_improve += 1

        # Log CSV
        row = {
            "epoch": ep,
            "train_loss": round(t_loss, 6), "val_loss": round(v_loss, 6),
            "train_miou": round(t_iou, 6), "val_miou": round(v_iou, 6),
            "train_acc": round(t_acc, 6), "val_acc": round(v_acc, 6),
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
        }
        for c in range(config.NUM_CLASSES):
            row[f"iou_c{c}"] = round(pc_means[c], 4) if not np.isnan(pc_means[c]) else "N/A"

        exists = METRICS_CSV.exists()
        with METRICS_CSV.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if not exists:
                w.writeheader()
            w.writerow(row)

        # Print
        cls_str = " | ".join(
            f"C{c}={pc_means[c]:.3f}" if not np.isnan(pc_means[c]) else f"C{c}=N/A"
            for c in range(config.NUM_CLASSES)
        )
        tag = "*** BEST ***" if improved else f"no-improve {no_improve}/{config.EARLY_STOPPING_PATIENCE}"
        print(
            f"\nEp {ep}: Train L={t_loss:.4f} mIoU={t_iou:.4f} Acc={t_acc:.4f}"
            f" | Val L={v_loss:.4f} mIoU={v_iou:.4f} Acc={v_acc:.4f}"
            f"\n  {cls_str}"
            f"\n  Best ep={best_epoch} mIoU={best_miou:.4f} [{tag}]\n"
        )

        if no_improve >= config.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping after {config.EARLY_STOPPING_PATIENCE} epochs without improvement.")
            break

    # ---- Done ----
    print(f"\n{'='*60}")
    print(f"DONE | Best Epoch: {best_epoch} | Best Val mIoU: {best_miou:.4f}")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"Metrics CSV: {METRICS_CSV}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
