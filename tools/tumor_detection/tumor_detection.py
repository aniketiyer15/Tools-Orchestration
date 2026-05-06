#!/usr/bin/env python3
"""Tumor detection — segments tumor regions in histopathology patches using FCN-ResNet50."""

import argparse
import logging
import shutil
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from tools._shared.device import get_device, gpu_id
except ImportError:

    def get_device(r="auto"):
        import torch

        if r == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def gpu_id(d):
        import torch

        if d == "cpu":
            return -1
        return int(d.split(":")[1]) if ":" in d else 0


from tiatoolbox.models.engine.semantic_segmentor import SemanticSegmentor

warnings.filterwarnings("ignore", module="tiatoolbox")

logger = logging.getLogger("tumor_detection")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

MIN_PAD_SIZE = (2048, 2048)
TUMOR_CHANNEL = 0
BINARY_THRESHOLD = 0.5


class _OverwriteSegmentor(SemanticSegmentor):
    """SemanticSegmentor that overwrites existing output directories."""

    def _prepare_save_dir(self, save_dir):
        save_dir = Path(save_dir or tempfile.mkdtemp())
        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = save_dir / ".tiatoolbox_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return save_dir, cache_dir


def _pad_image(image, target_size):
    """Pad image to at least target_size, centering the original."""
    w, h = image.size
    nw, nh = max(target_size[0], w), max(target_size[1], h)
    padded = Image.new("RGB", (nw, nh), (0, 0, 0))
    padded.paste(image, ((nw - w) // 2, (nh - h) // 2))
    return padded


def _load_prediction(output_dir):
    """Load prediction from tiatoolbox output (zarr or npy format)."""
    output_dir = Path(output_dir)

    # tiatoolbox 2.0: zarr format
    for zarr_path in output_dir.rglob("*.zarr"):
        import zarr

        store = zarr.open(str(zarr_path), mode="r")
        # Find the prediction array
        for key in store:
            arr = np.array(store[key])
            if arr.ndim >= 2:
                return arr
        break

    # tiatoolbox 1.x: npy format
    for npy_path in output_dir.rglob("*.npy"):
        if "raw" in npy_path.name:
            return np.load(str(npy_path))

    return None


def _save_mask(mask, path):
    """Save a float [0,1] or binary mask as grayscale PNG."""
    if mask.max() <= 1.0:
        mask = (mask * 255).astype(np.uint8)
    Image.fromarray(mask.astype(np.uint8)).save(path)


def process_image(input_path, output_dir="./masks", threshold=1.0):
    """Segment tumor in a histopathology patch and save masks.

    Args:
        input_path: Path to input image.
        output_dir: Directory to save tumor_mask.png and binary_mask.png.
        threshold: Minimum tumor percentage to keep (below this → blank mask).
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(input_path))
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")

    original = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    original_size = original.size

    temp_dir = Path(tempfile.mkdtemp(prefix="tumor_seg_"))
    try:
        # Pad and save temp image for tiatoolbox
        padded = _pad_image(original, MIN_PAD_SIZE)
        temp_img = temp_dir / "padded.png"
        padded.save(temp_img)

        # Run segmentation
        seg_dir = temp_dir / "seg_output"
        segmentor = SemanticSegmentor(
            model="fcn_resnet50_unet-bcss",
            num_workers=0,
            batch_size=1,
        )
        logger.info("Running segmentation on %s", input_path.name)
        segmentor.run(
            [temp_img],
            save_dir=seg_dir,
            patch_mode=True,
            patch_input_shape=[2048, 2048],
            overwrite=True,
        )

        # Load prediction
        prediction = _load_prediction(seg_dir)
        if prediction is None:
            raise FileNotFoundError("No prediction found in segmentor output")
        tumor_mask = prediction[:, :, TUMOR_CHANNEL]
        binary_mask = (tumor_mask > BINARY_THRESHOLD).astype(np.float32)

        # Check tumor percentage
        tumor_pct = np.mean(binary_mask) * 100
        logger.info("Tumor percentage: %.2f%%", tumor_pct)

        if tumor_pct <= threshold:
            logger.info("Below threshold (%.1f%%) — generating blank mask", threshold)
            tumor_mask = np.zeros_like(tumor_mask)
            binary_mask = np.zeros_like(binary_mask)

        # Resize to original dimensions if padded
        if original_size != (tumor_mask.shape[1], tumor_mask.shape[0]):
            tumor_mask = (
                np.array(
                    Image.fromarray((tumor_mask * 255).astype(np.uint8)).resize(
                        original_size, Image.NEAREST
                    )
                )
                / 255.0
            )
            binary_mask = (
                np.array(
                    Image.fromarray((binary_mask * 255).astype(np.uint8)).resize(
                        original_size, Image.NEAREST
                    )
                )
                / 255.0
            )

        # Save masks
        _save_mask(tumor_mask, output_dir / "tumor_mask.png")
        _save_mask(binary_mask, output_dir / "binary_mask.png")

        # Save GeoJSON overlay for WSI viewer
        try:
            from tools._shared.geojson import mask_to_contour_features, save_feature_collection, parse_patch_coords

            ox, oy = parse_patch_coords(input_path.name)
            features = mask_to_contour_features(
                binary_mask, ox, oy,
                properties={"class": "tumor", "tumor_pct": round(tumor_pct, 2)},
            )
            if features:
                save_feature_collection(
                    features, output_dir / "tumor_overlay.geojson", tool="tumor_detection"
                )
                logger.info("Saved GeoJSON overlay (%d regions)", len(features))
        except Exception as e:
            logger.warning("GeoJSON export failed (non-fatal): %s", e)

        logger.info("Saved masks to %s", output_dir)

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Tumor detection and segmentation")
    parser.add_argument("--input_dir", required=True, help="Path to input image")
    parser.add_argument("--output_dir", default="./masks", help="Output directory for masks")
    parser.add_argument("--threshold", type=float, default=1.0, help="Minimum tumor percentage")
    args = parser.parse_args()
    process_image(args.input_dir, args.output_dir, args.threshold)


if __name__ == "__main__":
    main()
