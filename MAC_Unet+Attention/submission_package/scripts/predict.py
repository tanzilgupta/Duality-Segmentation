#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from unetatt.constants import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES, PALETTE
from unetatt.data import SegmentationDataset, build_eval_augmentations, decode_mask
from unetatt.metrics import confusion_matrix_from_logits, metrics_from_confusion_matrix
from unetatt.model import build_model
from unetatt.utils import ensure_dir, get_device

MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference and optional evaluation")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a checkpoint produced by scripts/train.py",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Dataset directory containing Color_Images and optional Segmentation",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save predictions",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Inference batch size",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers for inference",
    )
    return parser.parse_args()


def denormalize(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = image * STD + MEAN
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).astype(np.uint8)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    safe_mask = np.clip(mask, 0, NUM_CLASSES - 1)
    color = PALETTE[safe_mask]
    color[mask == IGNORE_INDEX] = np.array([0, 0, 0], dtype=np.uint8)
    return color


def save_metrics(metrics: dict, output_dir: Path) -> None:
    payload = json.dumps(metrics, indent=2)
    (output_dir / "metrics.json").write_text(payload, encoding="utf-8")

    lines = [
        "Evaluation Metrics",
        "=" * 32,
        f"Mean IoU: {metrics['mean_iou']:.4f}",
        f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f}",
        "",
        "Per-class IoU:",
    ]
    for name in CLASS_NAMES:
        lines.append(f"- {name}: {metrics['class_iou'][name]:.4f}")
    (output_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    config["model"]["classes"] = NUM_CLASSES
    config["model"]["encoder_weights"] = None

    data_dir = Path(args.data_dir or config["data"].get("test_dir") or config["data"]["val_dir"])
    output_dir = Path(args.output_dir or (Path(args.checkpoint).resolve().parent / "predictions"))
    raw_dir = ensure_dir(output_dir / "raw_ids")
    index_dir = ensure_dir(output_dir / "train_ids")
    color_dir = ensure_dir(output_dir / "color")
    overlay_dir = ensure_dir(output_dir / "overlays")
    comparison_dir = ensure_dir(output_dir / "comparisons")

    gt_dir = data_dir / "Segmentation"
    has_ground_truth = gt_dir.exists() and any(gt_dir.glob("*.png"))

    device = get_device(prefer_mps=bool(config["system"].get("prefer_mps", True)))
    print(f"Using device: {device}")
    print(f"Running inference on: {data_dir}")

    dataset = SegmentationDataset(
        split_dir=data_dir,
        augment=build_eval_augmentations(),
        with_masks=has_ground_truth,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    confmat = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="predict", unit="batch")):
            images = batch["image"].to(device)
            logits = model(images)
            predictions = torch.argmax(logits, dim=1)

            if has_ground_truth:
                confmat += confusion_matrix_from_logits(logits, batch["mask"].to(device))

            for item_idx in range(images.shape[0]):
                original_height = int(batch["original_size"][0][item_idx])
                original_width = int(batch["original_size"][1][item_idx])
                name = batch["name"][item_idx]

                pred_idx = predictions[item_idx].detach().cpu().numpy()[:original_height, :original_width].astype(np.uint8)
                pred_raw = decode_mask(pred_idx)

                image_rgb = denormalize(batch["image"][item_idx])[:original_height, :original_width]
                pred_color = mask_to_color(pred_idx)
                overlay = cv2.addWeighted(image_rgb, 0.6, pred_color, 0.4, 0.0)

                cv2.imwrite(str(index_dir / f"{name}.png"), pred_idx)
                cv2.imwrite(str(raw_dir / f"{name}.png"), pred_raw)
                cv2.imwrite(str(color_dir / f"{name}.png"), cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(overlay_dir / f"{name}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

                if batch_idx < 6:
                    panels = [image_rgb]
                    if has_ground_truth:
                        gt_mask = batch["mask"][item_idx].detach().cpu().numpy()[:original_height, :original_width].astype(np.uint8)
                        gt_color = mask_to_color(gt_mask)
                        panels.append(gt_color)
                    panels.append(pred_color)
                    panels.append(overlay)
                    strip = np.concatenate(panels, axis=1)
                    cv2.imwrite(str(comparison_dir / f"{name}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

    if has_ground_truth:
        metrics = metrics_from_confusion_matrix(confmat)
        save_metrics(metrics, output_dir)
        print(f"Mean IoU: {metrics['mean_iou']:.4f}")
        print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")

    print(f"Saved predictions to: {output_dir}")
    print(f"Raw class-id masks ready in: {raw_dir}")


if __name__ == "__main__":
    main()
