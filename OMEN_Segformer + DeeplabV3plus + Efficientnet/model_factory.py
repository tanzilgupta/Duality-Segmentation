import os
import warnings
from pathlib import Path

import segmentation_models_pytorch as smp

import config


PROJECT_ROOT = Path(__file__).resolve().parent
TORCH_CACHE = PROJECT_ROOT / ".cache" / "torch"
HF_CACHE = PROJECT_ROOT / ".cache" / "huggingface"

TORCH_CACHE.mkdir(parents=True, exist_ok=True)
HF_CACHE.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE))
os.environ.setdefault("HF_HOME", str(HF_CACHE))


def build_model():
    model_kwargs = {
        "arch": config.MODEL_ARCH,
        "encoder_name": config.ENCODER_NAME,
        "encoder_weights": config.ENCODER_WEIGHTS,
        "in_channels": config.IN_CHANNELS,
        "classes": config.NUM_CLASSES,
        "activation": None,
    }

    try:
        return smp.create_model(**model_kwargs)
    except Exception as exc:
        if config.ENCODER_WEIGHTS is None:
            raise

        warnings.warn(
            "Falling back to encoder_weights=None because pretrained "
            f"weights could not be loaded: {exc}",
            RuntimeWarning,
        )
        model_kwargs["encoder_weights"] = None
        return smp.create_model(**model_kwargs)
