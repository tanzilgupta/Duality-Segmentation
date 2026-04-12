import argparse
import csv
import os
from pathlib import Path
import site
import sys


WORKSPACE = Path(__file__).resolve().parent
LOCAL_SITE_PACKAGES = WORKSPACE / "seg_env" / "Lib" / "site-packages"
if LOCAL_SITE_PACKAGES.exists():
    site.addsitedir(str(LOCAL_SITE_PACKAGES))
    sys.path.insert(0, str(LOCAL_SITE_PACKAGES))

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import cv2
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from data_loader import CLASS_MAP, SegDataset, apply_label_remaps, parse_label_remaps


os.environ.setdefault("TORCH_HOME", str(WORKSPACE / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(WORKSPACE / ".cache" / "huggingface"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    parser.add_argument("--encoder", default=config.ENCODER)
    parser.add_argument("--encoder-weights", default=config.ENCODER_WEIGHTS)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--patience", type=int, default=config.PATIENCE)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--output-dir", default="runs/deeplabv3plus_effb3_512")
    parser.add_argument("--loss", choices=["ce_dice", "ce_dice_lovasz"], default="ce_dice_lovasz")
    parser.add_argument("--class-weights", choices=["auto", "none"], default="auto")
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument(
        "--label-remap",
        action="append",
        default=[],
        help="Remap training/validation class index as FROM:TO, for example 2:3.",
    )
    args = parser.parse_args()
    if isinstance(args.encoder_weights, str) and args.encoder_weights.lower() in {"none", "null", ""}:
        args.encoder_weights = None
    return args


def build_model(args):
    try:
        return smp.DeepLabV3Plus(
            encoder_name=args.encoder,
            encoder_weights=args.encoder_weights,
            classes=config.NUM_CLASSES,
            activation=None,
        )
    except Exception as exc:
        if args.encoder_weights is None:
            raise
        print(f"Could not load {args.encoder} {args.encoder_weights} weights: {exc}")
        print("Falling back to the same EfficientNet encoder with random weights.")
        return smp.DeepLabV3Plus(
            encoder_name=args.encoder,
            encoder_weights=None,
            classes=config.NUM_CLASSES,
            activation=None,
        )


def compute_class_weights(dataset, num_classes, label_remaps=None):
    counts = np.zeros(num_classes, dtype=np.float64)
    for image_name in tqdm(dataset.images, desc="Class weights"):
        mask_path = Path(dataset.mask_dir) / image_name
        mask = cv2.imread(str(mask_path), 0)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        mapped = np.zeros_like(mask, dtype=np.uint8)
        for raw_value, class_index in CLASS_MAP.items():
            mapped[mask == raw_value] = class_index
        mapped = apply_label_remaps(mapped, label_remaps or {})

        counts += np.bincount(mapped.reshape(-1), minlength=num_classes)

    frequencies = counts / counts.sum()
    weights = 1.0 / np.sqrt(np.clip(frequencies, 1e-8, None))
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.35, 3.0)
    return torch.tensor(weights, dtype=torch.float32), counts


def fast_hist(preds, masks, num_classes):
    preds = torch.argmax(preds, dim=1)
    keep = (masks >= 0) & (masks < num_classes)
    values = num_classes * masks[keep] + preds[keep]
    hist = torch.bincount(values, minlength=num_classes ** 2)
    return hist.reshape(num_classes, num_classes).float()


def metrics_from_hist(hist):
    intersection = hist.diag()
    union = hist.sum(1) + hist.sum(0) - intersection
    valid = union > 0
    miou = (intersection[valid] / union[valid].clamp_min(1)).mean().item()
    accuracy = intersection.sum().item() / hist.sum().clamp_min(1).item()
    return miou, accuracy


def append_metrics(csv_path, row):
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def plot_metrics(csv_path, output_path):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping graph generation because matplotlib failed to import: {exc}")
        return

    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    epochs = [int(row["epoch"]) for row in rows]
    series = {
        "Loss": ["train_loss", "val_loss"],
        "mIoU": ["train_miou", "val_miou"],
        "Accuracy": ["train_acc", "val_acc"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (title, keys) in zip(axes, series.items()):
        for key in keys:
            ax.plot(epochs, [float(row[key]) for row in rows], marker="o", label=key)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_epoch(model, loader, criterion, optimizer, scaler, device, training, max_batches=None):
    model.train(training)
    total_loss = 0.0
    hist = torch.zeros(config.NUM_CLASSES, config.NUM_CLASSES, device=device)
    batch_count = 0
    description = "Training" if training else "Validation"

    loop = tqdm(loader, desc=description, leave=not training)
    for batch_idx, (imgs, masks) in enumerate(loop, start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                preds = model(imgs)
                loss = criterion(preds, masks)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item()
        hist += fast_hist(preds.detach(), masks, config.NUM_CLASSES)
        batch_count += 1

        miou, acc = metrics_from_hist(hist)
        loop.set_postfix(loss=total_loss / batch_count, miou=miou, acc=acc)

    miou, acc = metrics_from_hist(hist)
    return total_loss / max(batch_count, 1), miou, acc


def main():
    args = parse_args()
    label_remaps = parse_label_remaps(args.label_remap)
    torch.backends.cudnn.benchmark = True
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = output_dir / "metrics.csv"
    metrics_png = output_dir / "metrics.png"

    train_dataset = SegDataset(
        Path(config.DATA_DIR) / "rgb",
        Path(config.DATA_DIR) / "masks",
        img_size=args.img_size,
        augment=True,
        label_remaps=label_remaps,
    )
    val_dataset = SegDataset(
        Path(config.VAL_DATA_DIR) / "rgb",
        Path(config.VAL_DATA_DIR) / "seg",
        img_size=args.img_size,
        augment=False,
        label_remaps=label_remaps,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and config.DEVICE == "cuda" else "cpu")
    model = build_model(args).to(device)
    start_epoch = 1
    best_val_miou = -1.0
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = torch.load(args.resume, map_location=device)
        if isinstance(resume_checkpoint, dict) and "model_state_dict" in resume_checkpoint:
            model.load_state_dict(resume_checkpoint["model_state_dict"])
            start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
            best_val_miou = float(resume_checkpoint.get("best_val_miou", resume_checkpoint.get("val_miou", -1.0)))
        else:
            model.load_state_dict(resume_checkpoint)
        print(f"Resumed from {args.resume} | start_epoch={start_epoch} | best_val_mIoU={best_val_miou:.4f}")

    class_weights = None
    if args.class_weights == "auto":
        class_weights, class_counts = compute_class_weights(train_dataset, config.NUM_CLASSES, label_remaps)
        print("Class pixel counts:", class_counts.astype(np.int64).tolist())
        print("CE class weights:", [round(float(x), 4) for x in class_weights])
        class_weights = class_weights.to(device)

    dice_loss = smp.losses.DiceLoss(mode="multiclass")
    lovasz_loss = smp.losses.LovaszLoss(mode="multiclass", per_image=False)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)

    def criterion(preds, masks):
        loss = dice_loss(preds, masks) + ce_loss(preds, masks)
        if args.loss == "ce_dice_lovasz":
            loss = loss + 0.5 * lovasz_loss(preds, masks)
        return loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=3,
        factor=0.5,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if isinstance(resume_checkpoint, dict) and not args.reset_optimizer:
        if "optimizer_state_dict" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in resume_checkpoint and device.type == "cuda":
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
    for group in optimizer.param_groups:
        group["lr"] = args.lr

    print(f"Device: {device}")
    print(f"Model: DeepLabV3+ encoder={args.encoder} weights={args.encoder_weights}")
    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    print(f"Output dir: {output_dir}")
    if label_remaps:
        print(f"Label remaps: {label_remaps}")

    epochs_without_improvement = 0

    end_epoch = start_epoch + args.epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        print(f"\nEpoch {epoch}/{end_epoch}")

        train_loss, train_miou, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            training=True,
            max_batches=args.max_train_batches,
        )
        val_loss, val_miou, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            scaler,
            device,
            training=False,
            max_batches=args.max_val_batches,
        )
        scheduler.step(val_miou)

        print(
            f"Train Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )
        print(
            f"Val Loss:   {val_loss:.4f} | Val mIoU:   {val_miou:.4f} | "
            f"Val Acc:   {val_acc:.4f}"
        )

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "train_miou": f"{train_miou:.6f}",
            "val_miou": f"{val_miou:.6f}",
            "train_acc": f"{train_acc:.6f}",
            "val_acc": f"{val_acc:.6f}",
        }
        append_metrics(metrics_csv, row)
        plot_metrics(metrics_csv, metrics_png)

        last_checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "encoder": args.encoder,
            "encoder_weights": args.encoder_weights,
            "img_size": args.img_size,
            "num_classes": config.NUM_CLASSES,
            "val_miou": val_miou,
            "best_val_miou": best_val_miou,
            "epoch": epoch,
        }
        torch.save(last_checkpoint, output_dir / "last.pth")

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            epochs_without_improvement = 0
            last_checkpoint["best_val_miou"] = best_val_miou
            torch.save(last_checkpoint, output_dir / "best.pth")
            torch.save(last_checkpoint, "deeplabv3plus_efficientnet_best.pth")
            torch.save(model.state_dict(), "deeplabv3plus.pth")
            print(f"Saved best checkpoint with Val mIoU: {best_val_miou:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {args.patience} epochs without Val mIoU improvement.")
                break

    print(f"\nBest Val mIoU: {best_val_miou:.4f}")


if __name__ == "__main__":
    main()
