import os
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp
from tqdm import tqdm

# CONFIG
TEST_IMG_DIR = "dataset/test/Color_Images"
TEST_MASK_DIR = "dataset/test/Segmentation"

MODEL_PATH = "best_model.pth"
NUM_CLASSES = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# CLASS MAP
CLASS_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    27: 4,
    39: 5
}

# LOAD MODEL
model = smp.DeepLabV3Plus(
    encoder_name="resnet50",
    encoder_weights=None,
    classes=NUM_CLASSES,
    activation=None
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# LOSS
dice_loss = smp.losses.DiceLoss(mode="multiclass")
ce_loss = torch.nn.CrossEntropyLoss()

def compute_loss(preds, masks):
    return 0.8 * dice_loss(preds, masks) + 0.2 * ce_loss(preds, masks)

# PREPROCESS
def preprocess(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (512, 512))

    image = image.astype(np.float32) / 255.0
    image = (image - np.array([0.485, 0.456, 0.406])) / \
            np.array([0.229, 0.224, 0.225])

    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, 0)

    return torch.tensor(image, dtype=torch.float32)

# MASK PROCESS (FIXED)
def process_mask(mask):
    mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
    mask = mask.astype(np.uint8)

    unique_vals = np.unique(mask)

    # CASE 1: already mapped (0–5)
    if set(unique_vals).issubset(set(range(NUM_CLASSES))):
        return torch.tensor(mask, dtype=torch.long)

    # CASE 2: raw mask (0,1,2,3,27,39)
    mask_new = np.zeros_like(mask)
    for k, v in CLASS_MAP.items():
        mask_new[mask == k] = v

    return torch.tensor(mask_new, dtype=torch.long)

# METRICS
def iou_score(preds, masks):
    preds = torch.argmax(preds, dim=1)
    ious = []

    for cls in range(NUM_CLASSES):
        pred_inds = (preds == cls)
        target_inds = (masks == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        ious.append(intersection / union if union != 0 else 1.0)

    return np.mean(ious)

def pixel_accuracy(preds, masks):
    preds = torch.argmax(preds, dim=1)
    return (preds == masks).float().mean().item()

# EVALUATION
images = sorted(os.listdir(TEST_IMG_DIR))

total_loss = 0
total_iou = 0
total_acc = 0

for i, img_name in enumerate(tqdm(images)):

    img_path = os.path.join(TEST_IMG_DIR, img_name)
    mask_path = os.path.join(TEST_MASK_DIR, img_name)

    image = cv2.imread(img_path)
    mask = cv2.imread(mask_path, 0)

    input_tensor = preprocess(image).to(DEVICE)
    mask_tensor = process_mask(mask).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = model(input_tensor)
        loss = compute_loss(preds, mask_tensor)

    total_loss += loss.item()
    total_iou += iou_score(preds, mask_tensor)
    total_acc += pixel_accuracy(preds, mask_tensor)

# FINAL RESULTS
n = len(images)

print("\n TEST RESULTS")
print(f"Loss: {total_loss / n:.4f}")
print(f"IoU:  {total_iou / n:.4f}")
print(f"Acc:  {total_acc / n:.4f}")                        