import numpy as np
import csv
from pathlib import Path
import sys

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from data_loader import SegDataset
from model_factory import build_model
import config


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
METRICS_CSV = CHECKPOINT_DIR / "training_metrics.csv"
FINAL_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_epoch.pth"


# ---------------- DATA ----------------
IMG_DIR = config.TRAIN_IMG_DIR
MASK_DIR = config.TRAIN_MASK_DIR

dataset = SegDataset(IMG_DIR, MASK_DIR, config.IMG_SIZE)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])


train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=config.BATCH_SIZE,
    drop_last=False
)


# ---------------- MODEL ----------------
model = build_model()

device = config.DEVICE
model.to(device)

print(
    f"Training {config.MODEL_ARCH} with {config.ENCODER_NAME} "
    f"on {device}."
)
print(f"Saving per-epoch checkpoints in: {CHECKPOINT_DIR.resolve()}")
print(f"Saving metric history in: {METRICS_CSV.resolve()}")

if METRICS_CSV.exists():
    METRICS_CSV.unlink()


# ---------------- LOSS ----------------
dice_loss = smp.losses.DiceLoss(mode="multiclass")
ce_loss = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)

# 🔥 Scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    patience=3,
    factor=0.5
)

best_epoch = None
best_val_iou = float("-inf")
metrics_history = []


# ---------------- METRICS ----------------
def iou_score(preds, masks):
    preds = torch.argmax(preds, dim=1)
    iou_list = []

    for cls in range(config.NUM_CLASSES):
        pred_inds = (preds == cls)
        target_inds = (masks == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            iou_list.append(1.0)
        else:
            iou_list.append(intersection / union)

    return np.mean(iou_list)


def pixel_accuracy(preds, masks):
    preds = torch.argmax(preds, dim=1)
    correct = (preds == masks).sum().item()
    total = masks.numel()
    return correct / total


def checkpoint_name(epoch):
    arch = config.MODEL_ARCH.lower()
    encoder = config.ENCODER_NAME.replace("-", "_")
    return CHECKPOINT_DIR / f"{arch}_{encoder}_epoch_{epoch:03d}.pth"


def append_metrics(row):
    file_exists = METRICS_CSV.exists()

    with METRICS_CSV.open("a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ---------------- TRAINING ----------------
for epoch in range(config.EPOCHS):
    print(f"\n🚀 Epoch {epoch+1}/{config.EPOCHS}")

    # -------- TRAIN --------
    model.train()
    train_loss = 0
    train_iou = 0
    train_acc = 0
    train_count = 0

    train_loop = tqdm(train_loader, desc="Training")

    for imgs, masks in train_loop:
        imgs, masks = imgs.to(device), masks.to(device)

        preds = model(imgs)

        loss = dice_loss(preds, masks) + ce_loss(preds, masks)
        batch_iou = iou_score(preds, masks)
        batch_acc = pixel_accuracy(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_iou += batch_iou
        train_acc += batch_acc
        train_count += 1

        train_loop.set_postfix(
            loss=f"{loss.item():.4f}",
            miou=f"{batch_iou:.4f}",
            acc=f"{batch_acc:.4f}"
        )

    train_loss /= train_count
    train_iou /= train_count
    train_acc /= train_count


    # -------- VALIDATION --------
    model.eval()
    val_loss = 0
    val_iou = 0
    val_acc = 0
    val_count = 0

    val_loop = tqdm(val_loader, desc="Validation", leave=False)

    with torch.no_grad():
        for imgs, masks in val_loop:
            imgs, masks = imgs.to(device), masks.to(device)

            preds = model(imgs)

            loss = dice_loss(preds, masks) + ce_loss(preds, masks)
            batch_iou = iou_score(preds, masks)
            batch_acc = pixel_accuracy(preds, masks)

            val_loss += loss.item()
            val_iou += batch_iou
            val_acc += batch_acc
            val_count += 1

            val_loop.set_postfix(
                loss=f"{loss.item():.4f}",
                miou=f"{batch_iou:.4f}",
                acc=f"{batch_acc:.4f}"
            )

    val_loss /= val_count
    val_iou /= val_count
    val_acc /= val_count

    # 🔥 Scheduler step
    scheduler.step(val_iou)

    checkpoint_path = checkpoint_name(epoch + 1)
    torch.save(model.state_dict(), checkpoint_path)

    if val_iou > best_val_iou:
        best_val_iou = val_iou
        best_epoch = epoch + 1
        torch.save(model.state_dict(), config.CHECKPOINT_PATH)

    row = {
        "epoch": epoch + 1,
        "train_loss": round(train_loss, 6),
        "val_loss": round(val_loss, 6),
        "train_miou": round(train_iou, 6),
        "val_miou": round(val_iou, 6),
        "train_acc": round(train_acc, 6),
        "val_acc": round(val_acc, 6),
        "checkpoint": str(checkpoint_path),
    }
    metrics_history.append(row)
    append_metrics(row)

    print(
        f"Epoch {epoch+1} Summary\n"
        f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}\n"
        f"Train mIoU: {train_iou:.4f} | Val mIoU: {val_iou:.4f}\n"
        f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}\n"
        f"Saved: {checkpoint_path}"
    )


    # -------- PRINT --------
    print(f"""
✅ Epoch {epoch+1}
Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}
Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f} | Val Acc: {val_acc:.4f}
""")


# ---------------- SAVE ----------------
torch.save(model.state_dict(), FINAL_CHECKPOINT_PATH)

last_epoch = metrics_history[-1]
print("\nOverall Summary")
print(
    f"Best Epoch: {best_epoch} | Best Val mIoU: {best_val_iou:.4f}\n"
    f"Final Train Loss: {last_epoch['train_loss']:.4f} | "
    f"Final Val Loss: {last_epoch['val_loss']:.4f}\n"
    f"Final Train mIoU: {last_epoch['train_miou']:.4f} | "
    f"Final Val mIoU: {last_epoch['val_miou']:.4f}\n"
    f"Final Train Acc: {last_epoch['train_acc']:.4f} | "
    f"Final Val Acc: {last_epoch['val_acc']:.4f}\n"
    f"Best-model checkpoint: {config.CHECKPOINT_PATH}\n"
    f"Last-epoch checkpoint: {FINAL_CHECKPOINT_PATH}\n"
    f"Per-epoch checkpoints: {CHECKPOINT_DIR.resolve()}\n"
    f"Metrics CSV: {METRICS_CSV.resolve()}"
)
