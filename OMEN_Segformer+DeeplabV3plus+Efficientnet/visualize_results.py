"""
visualize_results.py - Generate training graphs and before/after test images.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import config
from model_factory import build_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ---- Paths ----
METRICS_CSV = "checkpoints/training_metrics_best.csv"
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_IMG_DIR = "dataset/test/Color_Images"
TEST_MASK_DIR = "dataset/test/Segmentation"

CLASS_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 27: 4, 39: 5}

# Color palette for overlay (BGR -> we'll use RGB)
PALETTE = np.array([
    [0,   0,   0],     # Class 0 - Black (background)
    [255, 0,   0],     # Class 1 - Red
    [0,   255, 0],     # Class 2 - Green
    [0,   0,   255],   # Class 3 - Blue
    [255, 255, 0],     # Class 4 - Yellow
    [255, 0,   255],   # Class 5 - Magenta
], dtype=np.uint8)

CLASS_NAMES = ["Background", "Class 1", "Class 2", "Class 3", "Class 4", "Class 5"]


def load_metrics():
    rows = []
    with open(METRICS_CSV, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def plot_training_curves(metrics):
    """Generate training loss, mIoU, and accuracy graphs."""
    epochs = [int(r["epoch"]) for r in metrics]
    train_loss = [float(r["train_loss"]) for r in metrics]
    val_loss = [float(r["val_loss"]) for r in metrics]
    train_miou = [float(r["train_miou"]) for r in metrics]
    val_miou = [float(r["val_miou"]) for r in metrics]
    train_acc = [float(r["train_acc"]) for r in metrics]
    val_acc = [float(r["val_acc"]) for r in metrics]
    lr = [float(r["lr"]) for r in metrics]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("DeepLabV3Plus + ResNet50 Training Analysis", fontsize=16, fontweight="bold")

    # --- Loss ---
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, "b-", linewidth=2, label="Train Loss", alpha=0.8)
    ax.plot(epochs, val_loss, "r-", linewidth=2, label="Val Loss", alpha=0.8)
    ax.fill_between(epochs, train_loss, val_loss, alpha=0.1, color="purple")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss (Dice + Focal)", fontsize=12)
    ax.set_title("Training & Validation Loss", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs))

    # --- mIoU ---
    ax = axes[0, 1]
    ax.plot(epochs, train_miou, "b-", linewidth=2, label="Train mIoU", alpha=0.8)
    ax.plot(epochs, val_miou, "r-", linewidth=2, label="Val mIoU", alpha=0.8)
    best_ep = epochs[np.argmax(val_miou)]
    best_val = max(val_miou)
    ax.axhline(y=best_val, color="green", linestyle="--", alpha=0.5, label=f"Best Val: {best_val:.4f} (Ep {best_ep})")
    ax.scatter([best_ep], [best_val], c="green", s=100, zorder=5, marker="*")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("mIoU", fontsize=12)
    ax.set_title("Mean IoU (mIoU)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs))

    # --- Accuracy ---
    ax = axes[1, 0]
    ax.plot(epochs, train_acc, "b-", linewidth=2, label="Train Acc", alpha=0.8)
    ax.plot(epochs, val_acc, "r-", linewidth=2, label="Val Acc", alpha=0.8)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Pixel Accuracy", fontsize=12)
    ax.set_title("Pixel Accuracy", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs))

    # --- Learning Rate ---
    ax = axes[1, 1]
    ax.plot(epochs, lr, "g-", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_title("Learning Rate Schedule (OneCycleLR)", fontsize=13, fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "training_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


def plot_per_class_iou(metrics):
    """Generate per-class IoU evolution graph."""
    epochs = [int(r["epoch"]) for r in metrics]
    fig, ax = plt.subplots(figsize=(14, 7))

    colors = ["#333333", "#e74c3c", "#2ecc71", "#3498db", "#f1c40f", "#9b59b6"]
    for c in range(config.NUM_CLASSES):
        key = f"iou_c{c}"
        vals = []
        for r in metrics:
            v = r.get(key, "N/A")
            vals.append(float(v) if v != "N/A" else np.nan)
        ax.plot(epochs, vals, linewidth=2, label=f"{CLASS_NAMES[c]} (C{c})", color=colors[c], alpha=0.85)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("IoU", fontsize=12)
    ax.set_title("Per-Class IoU Throughout Training", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, max(epochs))

    path = os.path.join(OUTPUT_DIR, "per_class_iou.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


def colorize_mask(mask):
    """Convert class-index mask to RGB color mask."""
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(PALETTE)):
        color[mask == c] = PALETTE[c]
    return color


def generate_test_samples():
    """Generate before/after images for 4 test samples."""
    device = config.DEVICE
    model = build_model()
    ckpt = config.CHECKPOINT_PATH
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    model.eval()

    images = sorted(os.listdir(TEST_IMG_DIR))
    # Pick 4 evenly-spaced samples
    indices = [0, len(images) // 4, len(images) // 2, 3 * len(images) // 4]
    selected = [images[i] for i in indices]

    fig = plt.figure(figsize=(20, 5 * len(selected)))
    gs = GridSpec(len(selected), 4, figure=fig, wspace=0.05, hspace=0.25)

    total_inference_time = 0

    for row_idx, img_name in enumerate(selected):
        img_path = os.path.join(TEST_IMG_DIR, img_name)
        mask_path = os.path.join(TEST_MASK_DIR, img_name)

        # Load original
        orig = cv2.imread(img_path)
        orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = orig.shape[:2]

        # Load GT mask
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mapped = np.zeros_like(gt_mask, dtype=np.uint8)
        for src, dst in CLASS_MAP.items():
            gt_mapped[gt_mask == src] = dst

        # Preprocess for model
        image = cv2.resize(orig, (config.IMG_SIZE, config.IMG_SIZE))
        image_norm = image.astype(np.float32) / 255.0
        image_norm = (image_norm - np.array(config.PIXEL_MEAN)) / np.array(config.PIXEL_STD)
        tensor = torch.tensor(image_norm.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(device)

        # Predict
        t0 = time.time()
        with torch.no_grad():
            pred = model(tensor)
            pred_mask = torch.argmax(pred, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        total_inference_time += time.time() - t0

        # Resize GT for display
        gt_display = cv2.resize(gt_mapped, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # Colorize
        gt_color = colorize_mask(gt_display)
        pred_color = colorize_mask(pred_mask)

        # Overlay on original
        image_resized = cv2.resize(orig, (config.IMG_SIZE, config.IMG_SIZE))
        overlay = cv2.addWeighted(image_resized, 0.5, pred_color, 0.5, 0)

        # Plot row: Original | GT Mask | Prediction | Overlay
        titles = ["Original Image", "Ground Truth", "Prediction", "Overlay"]
        imgs = [image_resized, gt_color, pred_color, overlay]
        for col, (title, img) in enumerate(zip(titles, imgs)):
            ax = fig.add_subplot(gs[row_idx, col])
            ax.imshow(img)
            if row_idx == 0:
                ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(img_name, fontsize=10, rotation=0, ha="right", va="center")

    fig.suptitle("Test Set: Before & After Segmentation", fontsize=18, fontweight="bold", y=1.01)
    path = os.path.join(OUTPUT_DIR, "test_samples.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    print(f"Avg inference time per image: {total_inference_time / len(selected):.3f}s")
    return path, total_inference_time / len(selected)


def plot_model_comparison():
    """Generate a model fit analysis chart."""
    metrics = load_metrics()
    epochs = [int(r["epoch"]) for r in metrics]
    train_miou = [float(r["train_miou"]) for r in metrics]
    val_miou = [float(r["val_miou"]) for r in metrics]
    gap = [t - v for t, v in zip(train_miou, val_miou)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Fit Analysis", fontsize=16, fontweight="bold")

    # Train vs Val mIoU
    ax1.plot(epochs, train_miou, "b-", linewidth=2, label="Train mIoU")
    ax1.plot(epochs, val_miou, "r-", linewidth=2, label="Val mIoU")
    ax1.fill_between(epochs, train_miou, val_miou, alpha=0.15, color="orange", label="Generalization Gap")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("mIoU")
    ax1.set_title("Overfitting Check: Train vs Val mIoU")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Gap chart
    ax2.plot(epochs, gap, "orange", linewidth=2)
    ax2.fill_between(epochs, 0, gap, alpha=0.2, color="orange")
    ax2.axhline(y=0.05, color="red", linestyle="--", alpha=0.5, label="Overfitting threshold (0.05)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Train mIoU - Val mIoU")
    ax2.set_title("Generalization Gap Over Training")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "model_fit_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


def main():
    print("=" * 60)
    print("VISUALIZATION & ANALYSIS")
    print("=" * 60)

    # 1. Load metrics
    metrics = load_metrics()
    n_epochs = len(metrics)
    best_epoch_row = max(metrics, key=lambda r: float(r["val_miou"]))
    best_ep = int(best_epoch_row["epoch"])
    best_miou = float(best_epoch_row["val_miou"])

    print(f"\nTraining Summary:")
    print(f"  Total epochs trained: {n_epochs}")
    print(f"  Best epoch: {best_ep} | Best Val mIoU: {best_miou:.4f}")
    print(f"  Final Train Loss: {metrics[-1]['train_loss']} | Final Val Loss: {metrics[-1]['val_loss']}")
    print(f"  Final Train mIoU: {metrics[-1]['train_miou']} | Final Val mIoU: {metrics[-1]['val_miou']}")
    print(f"  Final Train Acc: {metrics[-1]['train_acc']} | Final Val Acc: {metrics[-1]['val_acc']}")

    # 2. Generate graphs
    print("\nGenerating training curves...")
    plot_training_curves(metrics)

    print("Generating per-class IoU plot...")
    plot_per_class_iou(metrics)

    print("Generating model fit analysis...")
    plot_model_comparison()

    # 3. Generate test samples
    print("\nGenerating test before/after images...")
    _, avg_inference = generate_test_samples()

    # 4. Timing estimates
    # training: ~50 epochs, estimate from file timestamps
    print(f"\n{'='*60}")
    print("TIMING ESTIMATES")
    print(f"  Epochs trained: {n_epochs}")
    print(f"  Avg inference time/image: {avg_inference:.3f}s")
    print(f"  Est. total test time (1002 images): {avg_inference * 1002:.1f}s ({avg_inference * 1002 / 60:.1f} min)")
    print(f"{'='*60}")
    print(f"\nAll outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")


if __name__ == "__main__":
    main()
