"""Utility functions for MIPHEI-ViT inference (stripped from full utils.py)."""


def validate_load_info(load_info):
    """Validate model.load_state_dict(..., strict=False) result."""
    if load_info.unexpected_keys:
        raise ValueError(f"Unexpected keys in state_dict: {load_info.unexpected_keys}")
    for key in load_info.missing_keys:
        if ".lora" in key:
            raise ValueError(f"Missing LoRA checkpoint: {key}")
        elif not any(part in key for part in ["encoder.vit.", "encoder.model."]):
            raise ValueError(f"Missing key: {key}")
