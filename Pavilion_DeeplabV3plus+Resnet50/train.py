import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import segmentation_models_pytorch as smp
import numpy as np
from tqdm import tqdm
import multiprocessing

from data_loader import SegDataset
import config

# CONFIG
IMG_DIR = "dataset/train/train/rgb"
MASK_DIR = "dataset/train/train/masks"

BATCH_SIZE = config.BATCH_SIZE
EPOCHS = config.EPOCHS
NUM_CLASSES = config.NUM_CLASSES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():

    # DATA
    dataset = SegDataset(IMG_DIR, MASK_DIR)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # MODEL
    model = smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        classes=NUM_CLASSES,
        activation=None
    ).to(DEVICE)

    # LOSS
    ce_loss = nn.CrossEntropyLoss()

    dice_loss = smp.losses.DiceLoss(
        mode="multiclass",
        from_logits=True,
        smooth=1.0
    )

    def compute_loss(preds, masks):
        d = dice_loss(preds, masks)
        c = ce_loss(preds, masks)

        if torch.isnan(d):
            d = torch.tensor(0.0, device=preds.device)

        return 0.9 * d + 0.1 * c

    # OPTIMIZER
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=7e-5,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    # METRICS
    def iou_score(preds, masks):
        preds = torch.argmax(preds, dim=1)
        ious = []

        for cls in range(NUM_CLASSES):
            pred_inds = (preds == cls)
            target_inds = (masks == cls)

            union = (pred_inds | target_inds).sum().item()
            if union == 0:
                continue

            intersection = (pred_inds & target_inds).sum().item()
            ious.append(intersection / union)

        return np.mean(ious) if ious else 0

    def pixel_accuracy(preds, masks):
        preds = torch.argmax(preds, dim=1)
        return (preds == masks).float().mean().item()

    # TRAINING
    best_iou = 0

    for epoch in range(EPOCHS):
        print(f"\n Epoch {epoch+1}/{EPOCHS}")

        #  TRAIN 
        model.train()
        train_loss, train_iou = 0, 0

        train_loop = tqdm(train_loader, desc="Training")

        for imgs, masks in train_loop:
            imgs = imgs.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()

            preds = model(imgs)
            preds = torch.clamp(preds, -10, 10)

            loss = compute_loss(preds, masks)

            loss.backward()

            #  gradient clipping (stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            train_loss += loss.item()
            train_iou += iou_score(preds, masks)

            train_loop.set_postfix(loss=loss.item())

        scheduler.step()

        train_loss /= len(train_loader)
        train_iou /= len(train_loader)

        # VALIDATION 
        model.eval()
        val_loss, val_iou, val_acc = 0, 0, 0

        val_loop = tqdm(val_loader, desc="Validation", leave=False)

        with torch.no_grad():
            for imgs, masks in val_loop:
                imgs = imgs.to(DEVICE, non_blocking=True)
                masks = masks.to(DEVICE, non_blocking=True)

                preds = model(imgs)
                loss = compute_loss(preds, masks)

                val_loss += loss.item()
                val_iou += iou_score(preds, masks)
                val_acc += pixel_accuracy(preds, masks)

        val_loss /= len(val_loader)
        val_iou /= len(val_loader)
        val_acc /= len(val_loader)

        #  SAVE BEST 
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "best_model.pth")
            print(f" Best Model Saved (IoU={val_iou:.4f})")

        print(f"""
 Epoch {epoch+1}
Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}
Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f} | Val Acc: {val_acc:.4f}
""")

    # save final
    torch.save(model.state_dict(), "last_model.pth")


# ENTRY POINT
if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()