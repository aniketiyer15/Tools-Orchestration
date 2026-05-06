"""Utilities for tubule segmentation model loading."""

import os

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import CustomObjectScope

from metrics import dice_loss, dice_coef, bce_dice_loss, focal_loss, iou
from MobileNetV2 import relu6


def create_dir(path):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def load_model_weight(path):
    """Load a Keras model with custom metric objects."""
    with CustomObjectScope({
        "dice_loss": dice_loss,
        "dice_coef": dice_coef,
        "bce_dice_loss": bce_dice_loss,
        "focal_loss": focal_loss,
        "iou": iou,
        "relu6": relu6,
    }):
        return load_model(path)
