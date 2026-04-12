import argparse
import csv
from pathlib import Path
import site
import sys


WORKSPACE = Path(__file__).resolve().parent
LOCAL_SITE_PACKAGES = WORKSPACE / "seg_env" / "Lib" / "site-packages"
if LOCAL_SITE_PACKAGES.exists():
    site.addsitedir(str(LOCAL_SITE_PACKAGES))
    sys.path.insert(0, str(LOCAL_SITE_PACKAGES))

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import config
from data_loader import CLASS_MAP, IMAGENET_MEAN, IMAGENET_STD


INVERSE_CLASS_MAP = {class_index: raw_value for raw_value, class_index in CLASS_MAP.items()}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/deeplabv3plus_effb3_512/best.pth")
    parser.add_argument("--image-dir", default="dataset/test/Color_Images")
    parser.add_argument("--mask-dir", default="dataset/test/Segmentation")
    parser.add_argument("--output-dir", default="runs/deeplabv3plus_effb3_512/test_predictions")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Average normal and horizontal-flip predictions.")
    parser.add_argument(
        "--remap-pred",
        action="append",
        default=[],
        help="Remap predicted class index as FROM:TO, for example 2:3.",
    )
    return parser.parse_args()


class TestSegDataset(Dataset):
    def __init__(self, image_dir, mask_dir=None, img_size=512):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.img_size = img_size
        self.images = sorted(p for p in self.image_dir.glob("*.png"))
        if not self.images:
            raise FileNotFoundError(f"No PNG images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        original_h, original_w = image.shape[:2]
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32) / 255.0
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        image = image.transpose(2, 0, 1)

        item = {
            "image": torch.from_numpy(image).float(),
            "name": image_path.name,
            "height": original_h,
            "width": original_w,
        }

        if self.mask_dir:
            mask_path = self.mask_dir / image_path.name
            mask = cv2.imread(str(mask_path), 0)
            if mask is None:
                raise FileNotFoundError(f"Could not read mask: {mask_path}")

            mask_new = np.zeros_like(mask, dtype=np.uint8)
            for raw_value, class_index in CLASS_MAP.items():
                mask_new[mask == raw_value] = class_index
            item["mask"] = torch.from_numpy(mask_new).long()

        return item


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        encoder = checkpoint.get("encoder", config.ENCODER)
        img_size = checkpoint.get("img_size", config.IMG_SIZE)
        state_dict = checkpoint["model_state_dict"]
    else:
        encoder = config.ENCODER
        img_size = config.IMG_SIZE
        state_dict = checkpoint

    model = smp.DeepLabV3Plus(
        encoder_name=encoder,
        encoder_weights=None,
        classes=config.NUM_CLASSES,
        activation=None,
    )
    model.load_state_dict(state_dict)
    return model, img_size


def fast_hist(preds, masks, num_classes):
    keep = (masks >= 0) & (masks < num_classes)
    values = num_classes * masks[keep] + preds[keep]
    hist = torch.bincount(values, minlength=num_classes ** 2)
    return hist.reshape(num_classes, num_classes).float()


def metrics_from_hist(hist):
    intersection = hist.diag()
    union = hist.sum(1) + hist.sum(0) - intersection
    valid = union > 0
    per_class_iou = torch.zeros_like(intersection)
    per_class_iou[valid] = intersection[valid] / union[valid].clamp_min(1)
    miou = per_class_iou[valid].mean().item()
    accuracy = intersection.sum().item() / hist.sum().clamp_min(1).item()
    return miou, accuracy, per_class_iou.cpu().numpy()


def to_raw_mask(prediction):
    raw = np.zeros_like(prediction, dtype=np.uint8)
    for class_index, raw_value in INVERSE_CLASS_MAP.items():
        raw[prediction == class_index] = raw_value
    return raw


def parse_remaps(remap_args):
    remaps = {}
    for item in remap_args:
        try:
            source, target = item.split(":")
            remaps[int(source)] = int(target)
        except ValueError as exc:
            raise ValueError(f"Invalid --remap-pred value {item!r}. Use FROM:TO, for example 2:3.") from exc
    return remaps


def apply_remaps(prediction, remaps):
    if not remaps:
        return prediction
    remapped = prediction.copy()
    for source, target in remaps.items():
        remapped[prediction == source] = target
    return remapped


def main():
    args = parse_args()
    remaps = parse_remaps(args.remap_pred)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and config.DEVICE == "cuda" else "cpu")
    model, img_size = load_model(args.checkpoint)
    model.to(device)
    model.eval()

    has_masks = args.mask_dir and Path(args.mask_dir).exists()
    dataset = TestSegDataset(args.image_dir, args.mask_dir if has_masks else None, img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    hist = torch.zeros(config.NUM_CLASSES, config.NUM_CLASSES, device=device)
    per_image_rows = []

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test images: {len(dataset)}")
    print(f"Saving predictions: {args.save_predictions} -> {output_dir}")
    if remaps:
        print(f"Prediction remaps: {remaps}")

    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            images = batch["image"].to(device, non_blocking=True)
            logits = model(images)
            if args.tta:
                flipped_logits = model(torch.flip(images, dims=[3]))
                logits = (logits + torch.flip(flipped_logits, dims=[3])) * 0.5

            preds_small = torch.argmax(logits, dim=1)

            for i, name in enumerate(batch["name"]):
                height = int(batch["height"][i])
                width = int(batch["width"][i])
                pred = preds_small[i].cpu().numpy().astype(np.uint8)
                pred = cv2.resize(pred, (width, height), interpolation=cv2.INTER_NEAREST)
                pred = apply_remaps(pred, remaps)

                if args.save_predictions:
                    cv2.imwrite(str(output_dir / name), to_raw_mask(pred))

                if has_masks:
                    mask = batch["mask"][i].to(device)
                    pred_tensor = torch.from_numpy(pred).to(device).long()
                    image_hist = fast_hist(pred_tensor, mask, config.NUM_CLASSES)
                    hist += image_hist
                    image_miou, image_acc, _ = metrics_from_hist(image_hist)
                    per_image_rows.append(
                        {
                            "image": name,
                            "miou": f"{image_miou:.6f}",
                            "accuracy": f"{image_acc:.6f}",
                        }
                    )

    if has_masks:
        miou, accuracy, per_class_iou = metrics_from_hist(hist)
        print(f"Test mIoU: {miou:.4f}")
        print(f"Test Accuracy: {accuracy:.4f}")
        for class_index, iou in enumerate(per_class_iou):
            print(f"Class {class_index} IoU: {iou:.4f}")

        with (output_dir / "test_summary.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            writer.writerow(["test_miou", f"{miou:.6f}"])
            writer.writerow(["test_accuracy", f"{accuracy:.6f}"])
            for class_index, iou in enumerate(per_class_iou):
                writer.writerow([f"class_{class_index}_iou", f"{iou:.6f}"])

        with (output_dir / "per_image_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "miou", "accuracy"])
            writer.writeheader()
            writer.writerows(per_image_rows)


if __name__ == "__main__":
    main()
