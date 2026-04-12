#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

from unetatt.constants import CLASS_NAMES, NUM_CLASSES
from unetatt.data import create_dataloaders
from unetatt.losses import HybridSegmentationLoss
from unetatt.metrics import confusion_matrix_from_logits, metrics_from_confusion_matrix
from unetatt.model import build_model, set_encoder_trainable
from unetatt.utils import (
    count_trainable_parameters,
    flatten_metrics,
    get_device,
    load_yaml,
    make_run_dir,
    save_json,
    save_yaml,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Attention U-Net for the hackathon dataset")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "sanity.yaml"),
        help="Path to a YAML training config",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path to initialize model weights from",
    )
    return parser.parse_args()


def resolve_device(config: dict[str, Any]) -> torch.device:
    requested = str(config["system"].get("device", "auto")).lower()
    if requested == "auto":
        return get_device(prefer_mps=bool(config["system"].get("prefer_mps", True)))
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def maybe_enable_channels_last(images: torch.Tensor, enabled: bool) -> torch.Tensor:
    if enabled and images.ndim == 4:
        return images.contiguous(memory_format=torch.channels_last)
    return images


def train_or_eval_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    channels_last: bool,
    optimizer: torch.optim.Optimizer | None = None,
    grad_accum_steps: int = 1,
    grad_clip_norm: float | None = None,
) -> tuple[float, dict[str, Any]]:
    is_training = optimizer is not None
    model.train(is_training)
    if is_training:
        optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_items = 0
    confmat = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    progress = tqdm(loader, leave=False, desc="train" if is_training else "val", unit="batch")

    for step, batch in enumerate(progress, start=1):
        images = batch["image"].to(device)
        targets = batch["mask"].to(device)
        images = maybe_enable_channels_last(images, channels_last)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            raw_loss = criterion(logits, targets)

        batch_size = images.shape[0]
        total_loss += float(raw_loss.detach().item()) * batch_size
        total_items += batch_size
        confmat += confusion_matrix_from_logits(logits, targets)

        if is_training:
            loss = raw_loss / grad_accum_steps
            loss.backward()
            should_step = step % grad_accum_steps == 0 or step == len(loader)
            if should_step:
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        metrics = metrics_from_confusion_matrix(confmat)
        progress.set_postfix(
            loss=f"{(total_loss / max(total_items, 1)):.4f}",
            miou=f"{metrics['mean_iou']:.4f}",
            acc=f"{metrics['pixel_accuracy']:.4f}",
        )

    epoch_loss = total_loss / max(total_items, 1)
    return epoch_loss, metrics_from_confusion_matrix(confmat)


def save_curves(history: list[dict[str, float]], run_dir: Path) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_miou = [row["train_miou"] for row in history]
    val_miou = [row["val_miou"] for row in history]
    train_acc = [row["train_pixel_accuracy"] for row in history]
    val_acc = [row["val_pixel_accuracy"] for row in history]

    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(epochs, train_loss, label="train")
    plt.plot(epochs, val_loss, label="val")
    plt.title("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(epochs, train_miou, label="train")
    plt.plot(epochs, val_miou, label="val")
    plt.title("Mean IoU")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(epochs, train_acc, label="train")
    plt.plot(epochs, val_acc, label="val")
    plt.title("Pixel Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(epochs, val_miou, label="best metric")
    plt.title("Validation Focus")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(run_dir / "training_curves.png", dpi=160)
    plt.close()


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: dict[str, Any],
    epoch: int,
    best_miou: float,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "config": config,
        "epoch": epoch,
        "best_miou": best_miou,
    }


def load_initial_weights(model: nn.Module, checkpoint_path: str | Path, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)

    if isinstance(checkpoint, dict):
        epoch = checkpoint.get("epoch")
        best_miou = checkpoint.get("best_miou")
        print(
            f"Initialized model weights from {checkpoint_path}"
            f"{f' (source epoch {epoch})' if epoch is not None else ''}"
            f"{f', source best_mIoU {best_miou:.4f}' if isinstance(best_miou, (int, float)) else ''}"
        )
    else:
        print(f"Initialized model weights from {checkpoint_path}")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    config["model"]["classes"] = NUM_CLASSES

    set_seed(int(config["system"]["seed"]))
    torch.set_float32_matmul_precision("high")

    device = resolve_device(config)
    run_dir = make_run_dir(config["output"]["root_dir"], config["experiment_name"])
    save_yaml(run_dir / "config.yaml", config)

    channels_last = bool(config["system"].get("channels_last", True))
    if device.type == "mps" and channels_last:
        print("Disabling channels_last on MPS to avoid stride/view backward errors.")
        channels_last = False

    print(f"Run directory: {run_dir}")
    print(f"Device: {device}")

    train_loader, val_loader, class_weights = create_dataloaders(config)
    if class_weights is not None:
        class_weights_payload = {
            CLASS_NAMES[idx]: float(weight)
            for idx, weight in enumerate(class_weights.tolist())
        }
        save_json(run_dir / "class_weights.json", class_weights_payload)

    model = None
    try:
        model = build_model(config)
    except Exception as exc:
        if config["model"].get("encoder_weights") and config["model"].get("allow_untrained_fallback", True):
            print(
                "Could not initialize pretrained encoder weights. "
                "Falling back to encoder_weights=None for this run."
            )
            print(f"Original error: {exc}")
            config["model"]["encoder_weights"] = None
            save_yaml(run_dir / "config.yaml", config)
            model = build_model(config)
        else:
            raise

    model = model.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    if args.init_checkpoint:
        load_initial_weights(model, args.init_checkpoint, device)

    print(f"Trainable parameters: {count_trainable_parameters(model):,}")

    criterion = HybridSegmentationLoss(
        num_classes=NUM_CLASSES,
        class_weights=class_weights,
        ce_weight=float(config["loss"]["ce_weight"]),
        dice_weight=float(config["loss"]["dice_weight"]),
        focal_weight=float(config["loss"]["focal_weight"]),
        label_smoothing=float(config["training"].get("label_smoothing", 0.0)),
    )
    criterion.move_weights(device)

    optimizer = AdamW(
        params=model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    scheduler = CosineAnnealingLR(
        optimizer=optimizer,
        T_max=max(1, int(config["training"]["epochs"])),
        eta_min=float(config["training"]["lr"]) * 0.05,
    )

    freeze_epochs = int(config["training"].get("freeze_encoder_epochs", 0))
    early_stopping_patience = int(config["training"].get("early_stopping_patience", 8))
    grad_accum_steps = int(config["training"].get("grad_accum_steps", 1))
    grad_clip_norm = float(config["training"].get("grad_clip_norm", 0.0))
    history: list[dict[str, float]] = []
    best_miou = -1.0
    epochs_without_improvement = 0

    metrics_csv_path = run_dir / "metrics.csv"
    with metrics_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "train_miou",
                "val_miou",
                "train_pixel_accuracy",
                "val_pixel_accuracy",
                "lr",
            ],
        )
        writer.writeheader()

        for epoch in range(1, int(config["training"]["epochs"]) + 1):
            set_encoder_trainable(model, trainable=epoch > freeze_epochs)
            current_lr = float(optimizer.param_groups[0]["lr"])
            print(f"\nEpoch {epoch}/{config['training']['epochs']} | lr={current_lr:.6f}")

            train_loss, train_metrics = train_or_eval_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                channels_last=channels_last,
                optimizer=optimizer,
                grad_accum_steps=grad_accum_steps,
                grad_clip_norm=grad_clip_norm,
            )
            val_loss, val_metrics = train_or_eval_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                channels_last=channels_last,
                optimizer=None,
            )

            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_miou": round(float(train_metrics["mean_iou"]), 6),
                "val_miou": round(float(val_metrics["mean_iou"]), 6),
                "train_pixel_accuracy": round(float(train_metrics["pixel_accuracy"]), 6),
                "val_pixel_accuracy": round(float(val_metrics["pixel_accuracy"]), 6),
                "lr": round(current_lr, 8),
            }
            writer.writerow(row)
            csv_file.flush()
            history.append(row)

            print(
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"train_mIoU={train_metrics['mean_iou']:.4f} | val_mIoU={val_metrics['mean_iou']:.4f} | "
                f"val_acc={val_metrics['pixel_accuracy']:.4f}"
            )

            last_payload = checkpoint_payload(model, optimizer, scheduler, config, epoch, best_miou)
            torch.save(last_payload, run_dir / "last_checkpoint.pt")

            if float(val_metrics["mean_iou"]) > best_miou:
                best_miou = float(val_metrics["mean_iou"])
                epochs_without_improvement = 0
                best_payload = checkpoint_payload(model, optimizer, scheduler, config, epoch, best_miou)
                torch.save(best_payload, run_dir / "best_checkpoint.pt")
                save_json(
                    run_dir / "best_metrics.json",
                    {
                        "epoch": epoch,
                        "train": flatten_metrics(train_metrics),
                        "val": flatten_metrics(val_metrics),
                    },
                )
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= early_stopping_patience:
                print("Early stopping triggered.")
                break

    save_curves(history, run_dir)

    if history:
        summary = {
            "best_miou": best_miou,
            "best_checkpoint": str(run_dir / "best_checkpoint.pt"),
            "last_checkpoint": str(run_dir / "last_checkpoint.pt"),
            "epochs_completed": len(history),
        }
        save_json(run_dir / "training_summary.json", summary)

    print("\nTraining complete.")
    print(f"Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
