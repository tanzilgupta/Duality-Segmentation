try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


DATA_DIR = "dataset/train/train"
TRAIN_IMG_DIR = f"{DATA_DIR}/rgb"
TRAIN_MASK_DIR = f"{DATA_DIR}/masks"
VAL_IMG_DIR = "dataset/train/val/rgb"
VAL_MASK_DIR = "dataset/train/val/seg"

IMG_SIZE = 512
BATCH_SIZE = 8 if torch and torch.cuda.is_available() else 4
LR = 3e-4
EPOCHS = 50

IN_CHANNELS = 3
NUM_CLASSES = 6

MODEL_ARCH = "DeepLabV3Plus"
ENCODER_NAME = "resnet50"
ENCODER_WEIGHTS = "imagenet"
CHECKPOINT_PATH = "checkpoints/best_model.pth"
LAST_MODEL_PATH = "checkpoints/last_epoch.pth"
RESUME_STATE_PATH = "checkpoints/last_training_state.pt"
BEST_STATE_PATH = "checkpoints/best_training_state.pt"
RESUME_MODEL_FALLBACK = "checkpoints/last_epoch.pth"
RESUME_TRAINING = True
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.001
TARGET_VAL_ACC = 0.80
NUM_WORKERS = 0
PIN_MEMORY = bool(torch and torch.cuda.is_available())
AMP_ENABLED = bool(torch and torch.cuda.is_available())

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)

DEVICE = "cuda" if torch and torch.cuda.is_available() else "cpu"
