"""Factory for MIPHEI-ViT generator model (inference only)."""

import torch
from omegaconf import DictConfig

from .mipheivit import get_mipheivit


def get_generator(model_name: str, img_size: int, nc_in: int, nc_out: int, cfg: DictConfig
                  ) -> torch.nn.Module:
    if model_name.startswith("mipheivit"):
        ckpt_path = cfg.model.encoder.encoder_weights
        return get_mipheivit(
            cfg.model.encoder.encoder_name, img_size, nc_out, use_lora=True, ckpt_path=ckpt_path)
    else:
        raise NotImplementedError(f"Model {model_name} not available in inference-only build")
