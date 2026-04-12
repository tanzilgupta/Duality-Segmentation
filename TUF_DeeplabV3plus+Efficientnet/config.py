DATA_DIR = "dataset/train/train"
VAL_DATA_DIR = "dataset/train/val"

IMG_SIZE = 512
BATCH_SIZE = 4   # increase if GPU allows
LR = 1e-4
EPOCHS = 20

NUM_CLASSES = 6
DEVICE = "cuda"
ENCODER = "efficientnet-b3"
ENCODER_WEIGHTS = "imagenet"
NUM_WORKERS = 0
PATIENCE = 6
