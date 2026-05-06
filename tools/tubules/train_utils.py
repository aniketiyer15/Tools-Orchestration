"""Training utilities for tubule segmentation model (not used during inference)."""

import json
import os
from glob import glob

import cv2
from sklearn.utils import shuffle


def read_data(image_path, mask_path):
    """Read an image and mask pair for training."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    return image, mask


def read_params(path="params.json"):
    """Read training hyperparameters from JSON file."""
    with open(path, "r") as f:
        return json.loads(f.read())


def load_data(path):
    """Load training image and mask paths from a directory."""
    images = sorted(glob(os.path.join(path, "image", "*")))
    masks = sorted(glob(os.path.join(path, "mask", "*")))
    return images, masks


def shuffle_data(x, y, seed=42):
    """Shuffle image and mask lists together."""
    return shuffle(x, y, random_state=seed)
