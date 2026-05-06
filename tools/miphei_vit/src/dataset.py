"""Normalization layer for MIPHEI-ViT inference (stripped from full dataset.py)."""

from typing import Optional
import numpy as np


class NormalizationLayer:
    """Normalization for H&E input and mIF output.

    Modes:
        "he": (x - mean) / std with stats in 0-255 range
        "if": x / 255 * 1.8 - 0.9 (maps to [-0.9, 0.9])
    """

    def __init__(self, stats: Optional[dict] = None, mode: str = "he"):
        assert mode in ["he", "if"]
        if mode == "he":
            if stats is None:
                raise ValueError("stats must be provided for he mode")
            mean = np.array(stats["mean"])
            std = np.array(stats["std"])
            self.mean = np.float32(mean.reshape((1, 1, -1)))
            self.std = np.float32(std.reshape((1, 1, -1)))
        self.mode = mode

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "he":
            return (x - self.mean) / self.std
        return np.float32(x) / 255 * 1.8 - 0.9

    def unormalize(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "if":
            return (x + 0.9) * 255 / 1.8
        return x * self.std + self.mean
