from __future__ import annotations

import segmentation_models_pytorch as smp
from torch import nn


def build_model(config: dict) -> nn.Module:
    model_cfg = config["model"]
    arch = str(model_cfg["arch"]).lower()
    common_kwargs = {
        "encoder_name": model_cfg["encoder_name"],
        "encoder_weights": model_cfg.get("encoder_weights"),
        "in_channels": int(model_cfg.get("in_channels", 3)),
        "classes": int(model_cfg["classes"]),
    }
    if model_cfg.get("encoder_depth") is not None:
        common_kwargs["encoder_depth"] = int(model_cfg["encoder_depth"])
    if model_cfg.get("decoder_channels") is not None:
        common_kwargs["decoder_channels"] = tuple(int(item) for item in model_cfg["decoder_channels"])
    if model_cfg.get("decoder_use_batchnorm") is not None:
        common_kwargs["decoder_use_batchnorm"] = bool(model_cfg["decoder_use_batchnorm"])
    attention = model_cfg.get("decoder_attention_type")

    if arch == "unet":
        return smp.Unet(
            decoder_attention_type=attention,
            **common_kwargs,
        )
    if arch == "unetplusplus":
        return smp.UnetPlusPlus(
            decoder_attention_type=attention,
            **common_kwargs,
        )
    raise ValueError(f"Unsupported architecture: {model_cfg['arch']}")


def set_encoder_trainable(model: nn.Module, trainable: bool) -> None:
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return
    for param in encoder.parameters():
        param.requires_grad = trainable
