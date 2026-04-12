import csv
import sys
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from data_loader import SegDataset
from model_factory import build_model


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
BASELINE_METRICS_CSV = CHECKPOINT_DIR / "training_metrics.csv"
RESUME_METRICS_CSV = CHECKPOINT_DIR / "training_metrics_resume.csv"


def iou_score(preds, masks):
    preds = torch.argmax(preds, dim=1)
    iou_list = []

    for cls in range(config.NUM_CLASSES):
        pred_inds = preds == cls
        target_inds = masks == cls

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            iou_list.append(1.0)
        else:
            iou_list.append(intersection / union)

    return float(np.mean(iou_list))


def pixel_accuracy(preds, masks):
    preds = torch.argmax(preds, dim=1)
    correct = (preds == masks).sum().item()
    total = masks.numel()
    return correct / total


def fit_status(train_miou, val_miou, train_acc, val_acc):
    if (train_miou - val_miou) > 0.08 and (train_acc - val_acc) > 0.05:
        return "possible_overfitting"
    if train_miou < 0.45 and val_miou < 0.45 and train_acc < 0.80:
        return "possible_underfitting"
    return "healthy"


def dataloader_kwargs(shuffle, drop_last):
    kwargs = {
        "batch_size": config.BATCH_SIZE,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": config.NUM_WORKERS,
        "pin_memory": config.PIN_MEMORY,
    }

    if config.NUM_WORKERS > 0:
        kwargs["persistent_workers"] = True

    return kwargs


def checkpoint_name(epoch):
    arch = config.MODEL_ARCH.lower()
    encoder = config.ENCODER_NAME.replace("-", "_")
    return CHECKPOINT_DIR / f"{arch}_{encoder}_epoch_{epoch:03d}.pth"


def load_csv_rows(path):
    if not path.exists():
        return []

    with path.open("r", newline="") as csvfile:
        return list(csv.DictReader(csvfile))


def append_metrics(row):
    file_exists = RESUME_METRICS_CSV.exists()

    with RESUME_METRICS_CSV.open("a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_training_state(
    epoch,
    model,
    optimizer,
    scheduler,
    best_epoch,
    best_val_iou,
    epochs_without_improvement,
):
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_epoch": best_epoch,
        "best_val_iou": best_val_iou,
        "epochs_without_improvement": epochs_without_improvement,
    }
    torch.save(state, config.RESUME_STATE_PATH)
    return state


def restore_resume_state(model, optimizer, scheduler, device):
    resume_state_path = Path(config.RESUME_STATE_PATH)
    resume_model_fallback = Path(config.RESUME_MODEL_FALLBACK)

    if resume_state_path.exists():
        state = torch.load(resume_state_path, map_location=device)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        print(f"Resumed full training state from {resume_state_path}.")
        return (
            int(state.get("epoch", 0)),
            int(state.get("best_epoch", 0)) or None,
            float(state.get("best_val_iou", float("-inf"))),
            int(state.get("epochs_without_improvement", 0)),
        )

    if resume_model_fallback.exists():
        model.load_state_dict(torch.load(resume_model_fallback, map_location=device))
        baseline_rows = load_csv_rows(BASELINE_METRICS_CSV)
        start_epoch = int(baseline_rows[-1]["epoch"]) if baseline_rows else 0
        print(
            f"Loaded model weights from {resume_model_fallback}. "
            f"Continuing from epoch {start_epoch + 1} with the fixed validation split."
        )
        return start_epoch, None, float("-inf"), 0

    return 0, None, float("-inf"), 0


def evaluate(model, loader, dice_loss, ce_loss, device, use_amp):
    model.eval()
    val_loss = 0.0
    val_iou = 0.0
    val_acc = 0.0
    val_count = 0

    val_loop = tqdm(loader, desc="Validation", leave=False)

    with torch.no_grad():
        for imgs, masks in val_loop:
            imgs = imgs.to(device, non_blocking=config.PIN_MEMORY)
            masks = masks.to(device, non_blocking=config.PIN_MEMORY)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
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
                acc=f"{batch_acc:.4f}",
            )

    return (
        val_loss / val_count,
        val_iou / val_count,
        val_acc / val_count,
    )


def main():
    if config.DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True

    device = config.DEVICE
    use_amp = config.AMP_ENABLED and device == "cuda"

    train_dataset = SegDataset(
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        config.IMG_SIZE,
    )
    val_dataset = SegDataset(
        config.VAL_IMG_DIR,
        config.VAL_MASK_DIR,
        config.IMG_SIZE,
    )

    train_loader = DataLoader(train_dataset, **dataloader_kwargs(shuffle=True, drop_last=True))
    val_loader = DataLoader(val_dataset, **dataloader_kwargs(shuffle=False, drop_last=False))

    model = build_model().to(device)

    dice_loss = smp.losses.DiceLoss(mode="multiclass")
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=3,
        factor=0.5,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_epoch, best_val_iou, epochs_without_improvement = restore_resume_state(
        model,
        optimizer,
        scheduler,
        device,
    )

    if start_epoch >= config.EPOCHS:
        print(
            f"EPOCHS is currently {config.EPOCHS}, and resume state is already at "
            f"epoch {start_epoch}. Increase EPOCHS in config.py to continue."
        )
        return

    print(f"Training {config.MODEL_ARCH} with {config.ENCODER_NAME} on {device}.")
    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    print(f"Batch size: {config.BATCH_SIZE} | AMP: {use_amp}")
    print(f"Target val_acc: {config.TARGET_VAL_ACC:.2f}+")
    print(f"Resume log: {RESUME_METRICS_CSV.resolve()}")

    for epoch in range(start_epoch, config.EPOCHS):
        epoch_num = epoch + 1
        print(f"\nEpoch {epoch_num}/{config.EPOCHS}")

        model.train()
        train_loss = 0.0
        train_iou = 0.0
        train_acc = 0.0
        train_count = 0

        train_loop = tqdm(train_loader, desc=f"Train {epoch_num}", leave=False)

        for imgs, masks in train_loop:
            imgs = imgs.to(device, non_blocking=config.PIN_MEMORY)
            masks = masks.to(device, non_blocking=config.PIN_MEMORY)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                preds = model(imgs)
                loss = dice_loss(preds, masks) + ce_loss(preds, masks)

            batch_iou = iou_score(preds, masks)
            batch_acc = pixel_accuracy(preds, masks)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            train_iou += batch_iou
            train_acc += batch_acc
            train_count += 1

            train_loop.set_postfix(
                loss=f"{loss.item():.4f}",
                miou=f"{batch_iou:.4f}",
                acc=f"{batch_acc:.4f}",
            )

        train_loss /= train_count
        train_iou /= train_count
        train_acc /= train_count

        val_loss, val_iou, val_acc = evaluate(
            model,
            val_loader,
            dice_loss,
            ce_loss,
            device,
            use_amp,
        )
        scheduler.step(val_iou)

        checkpoint_path = checkpoint_name(epoch_num)
        torch.save(model.state_dict(), checkpoint_path)
        torch.save(model.state_dict(), config.LAST_MODEL_PATH)

        improved = val_iou > (best_val_iou + config.EARLY_STOPPING_MIN_DELTA)
        if improved:
            best_val_iou = val_iou
            best_epoch = epoch_num
            epochs_without_improvement = 0
            torch.save(model.state_dict(), config.CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1

        state = save_training_state(
            epoch_num,
            model,
            optimizer,
            scheduler,
            best_epoch,
            best_val_iou,
            epochs_without_improvement,
        )
        if improved:
            torch.save(state, config.BEST_STATE_PATH)

        status = fit_status(train_miou=train_iou, val_miou=val_iou, train_acc=train_acc, val_acc=val_acc)
        append_metrics(
            {
                "epoch": epoch_num,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_miou": round(train_iou, 6),
                "val_miou": round(val_iou, 6),
                "train_acc": round(train_acc, 6),
                "val_acc": round(val_acc, 6),
                "checkpoint": str(checkpoint_path),
            }
        )

        target_msg = "reached" if val_acc >= config.TARGET_VAL_ACC else "not reached"
        print(
            f"Epoch {epoch_num} Summary\n"
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}\n"
            f"Train mIoU: {train_iou:.4f} | Val mIoU: {val_iou:.4f}\n"
            f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}\n"
            f"Fit Status: {status} | Target {target_msg}\n"
            f"Saved: {checkpoint_path}"
        )

        if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping triggered after {config.EARLY_STOPPING_PATIENCE} "
                f"epochs without val_mIoU improvement."
            )
            break

    resume_rows = load_csv_rows(RESUME_METRICS_CSV)
    if not resume_rows:
        return

    last_epoch = resume_rows[-1]
    print("\nOverall Summary")
    print(
        f"Best Epoch: {best_epoch} | Best Val mIoU: {best_val_iou:.4f}\n"
        f"Final Train Loss: {float(last_epoch['train_loss']):.4f} | "
        f"Final Val Loss: {float(last_epoch['val_loss']):.4f}\n"
        f"Final Train mIoU: {float(last_epoch['train_miou']):.4f} | "
        f"Final Val mIoU: {float(last_epoch['val_miou']):.4f}\n"
        f"Final Train Acc: {float(last_epoch['train_acc']):.4f} | "
        f"Final Val Acc: {float(last_epoch['val_acc']):.4f}\n"
        f"Best-model checkpoint: {config.CHECKPOINT_PATH}\n"
        f"Last-epoch checkpoint: {config.LAST_MODEL_PATH}\n"
        f"Resume state: {config.RESUME_STATE_PATH}\n"
        f"Resume metrics CSV: {RESUME_METRICS_CSV.resolve()}"
    )


if __name__ == "__main__":
    main()
