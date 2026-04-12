import os
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp
from tqdm import tqdm

# CONFIG
TEST_IMG_DIR = "dataset/test/Color_Images"
OUTPUT_MASK_DIR = "outputs/masks"
OUTPUT_COLOR_DIR = "outputs/color"
OUTPUT_OVERLAY_DIR = "outputs/overlay"

MODEL_PATH = "best_model.pth"
NUM_CLASSES = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 512

# create folders
os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)
os.makedirs(OUTPUT_COLOR_DIR, exist_ok=True)
os.makedirs(OUTPUT_OVERLAY_DIR, exist_ok=True)

# COLOR MAP
COLOR_MAP = {
    0: (0, 0, 0),        # background
    1: (255, 0, 0),      # red
    2: (0, 255, 0),      # green
    3: (0, 0, 255),      # blue
    4: (255, 255, 0),    # yellow
    5: (255, 0, 255)     # magenta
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

# PREPROCESS
def preprocess(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))

    image_resized = image_resized.astype(np.float32) / 255.0
    image_resized = (image_resized - np.array([0.485, 0.456, 0.406])) / \
                    np.array([0.229, 0.224, 0.225])

    image_resized = np.transpose(image_resized, (2, 0, 1))
    return torch.tensor(image_resized, dtype=torch.float32).unsqueeze(0)

# COLORIZE
def colorize_mask(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls, color in COLOR_MAP.items():
        color_mask[mask == cls] = color

    return color_mask

# INFERENCE
images = sorted(os.listdir(TEST_IMG_DIR))

for img_name in tqdm(images):

    img_path = os.path.join(TEST_IMG_DIR, img_name)
    image = cv2.imread(img_path)

    input_tensor = preprocess(image).to(DEVICE)

    with torch.no_grad():
        preds = model(input_tensor)

    pred_mask = torch.argmax(preds, dim=1).squeeze().cpu().numpy()

    # resize back to original size
    h, w = image.shape[:2]
    pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # SAVE RAW MASK
    mask_path = os.path.join(OUTPUT_MASK_DIR, img_name)
    cv2.imwrite(mask_path, pred_mask.astype(np.uint8))

    # SAVE COLOR MASK
    color_mask = colorize_mask(pred_mask)
    color_path = os.path.join(OUTPUT_COLOR_DIR, img_name)
    cv2.imwrite(color_path, color_mask)

    # SAVE OVERLAY
    overlay = cv2.addWeighted(image, 0.6, color_mask, 0.4, 0)
    overlay_path = os.path.join(OUTPUT_OVERLAY_DIR, img_name)
    cv2.imwrite(overlay_path, overlay)

print(" Outputs saved in:")
print(" - masks/")
print(" - color/")
print(" - overlay/")