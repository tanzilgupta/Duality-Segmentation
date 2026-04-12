import os

import cv2
import numpy as np
import torch

import config
from model_factory import build_model

device = config.DEVICE


def load_model():
    model = build_model()

    if not os.path.exists(config.CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {config.CHECKPOINT_PATH}. Run train_best.py first."
        )

    model.load_state_dict(torch.load(config.CHECKPOINT_PATH, map_location=device))
    model.eval()
    model.to(device)
    return model


def predict(img_path):
    model = load_model()
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, (config.IMG_SIZE, config.IMG_SIZE))
    image = image.astype(np.float32) / 255.0
    image = (image - np.array(config.PIXEL_MEAN)) / np.array(config.PIXEL_STD)
    image = image.transpose(2, 0, 1)

    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(image)
        pred = torch.argmax(pred, dim=1).squeeze().cpu().numpy()

    return pred


if __name__ == "__main__":
    pred = predict("dataset/test/Color_Images/0000060.png")
    print(np.unique(pred))
