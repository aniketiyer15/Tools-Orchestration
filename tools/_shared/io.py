"""Shared I/O utilities for image loading, mask saving, and CSV output."""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def load_image(
    path: str,
    size: Optional[Tuple[int, int]] = None,
    grayscale: bool = False,
) -> np.ndarray:
    """Load an image with optional resize and color conversion.

    Args:
        path: Path to image file.
        size: Optional (width, height) to resize to.
        grayscale: If True, load as grayscale.

    Returns:
        NumPy array (H, W, C) for color or (H, W) for grayscale.

    Raises:
        ValueError: If image can't be read (missing or corrupt).
    """
    path = Path(path)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flag)

    if img is None:
        raise ValueError(f"Unable to read image: {path}")

    if not grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if size is not None:
        img = cv2.resize(img, size)

    return img


def save_mask(mask: np.ndarray, path: str) -> None:
    """Save a binary or grayscale mask as PNG.

    Args:
        mask: 2D array. Values are scaled to 0-255 if needed.
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if mask.dtype == bool:
        mask = mask.astype(np.uint8) * 255
    elif mask.max() <= 1.0 and mask.dtype in (np.float32, np.float64):
        mask = (mask * 255).astype(np.uint8)

    Image.fromarray(mask).save(str(path))


def save_features_csv(
    data: list,
    path: str,
    columns: Optional[list] = None,
    id_column: str = "slide_id",
) -> None:
    """Save feature data to CSV with consistent formatting.

    Args:
        data: List of dicts or list of lists.
        path: Output CSV path.
        columns: Column names (required if data is list of lists).
        id_column: Name of the ID column (for documentation, not enforced).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, pd.DataFrame):
        df = data
    elif data and isinstance(data[0], dict):
        df = pd.DataFrame(data)
    else:
        df = pd.DataFrame(data, columns=columns)

    df.to_csv(str(path), index=False)
