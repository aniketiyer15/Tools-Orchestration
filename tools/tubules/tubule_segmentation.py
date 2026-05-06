#!/usr/bin/env python3
"""Tubule segmentation — segments tubules in H&E patches using DKS-DoubleU-Net."""

import argparse
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.utils import CustomObjectScope
from tqdm import tqdm

try:
    from tools._shared.device import get_device, gpu_id
except ImportError:
    def get_device(r="auto"):
        import torch
        if r == "cpu": return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    def gpu_id(d):
        import torch
        if d == "cpu": return -1
        return int(d.split(":")[1]) if ":" in d else 0

from utils import load_model_weight

logger = logging.getLogger("tubule_seg")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL = SCRIPT_DIR / "model.h5"
MODEL_INPUT_SIZE = (512, 512)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def read_image(path):
    """Read and preprocess image for segmentation. Returns (tensor, original_size)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    size = img.shape[:2]  # (H, W)
    img = cv2.resize(img, MODEL_INPUT_SIZE)
    img = np.clip(img - np.median(img) + 127, 0, 255) / 255.0
    return np.expand_dims(img.astype(np.float32), axis=0), size


def segment_batch(model, image_paths, output_dir):
    """Segment tubules in a batch of images and save masks + GeoJSON overlay."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    geojson_features = []
    for path in tqdm(image_paths, desc="Segmenting"):
        try:
            tensor, (h, w) = read_image(path)
            pred = model.predict(tensor, verbose=0)
            mask = pred[0][..., -1]  # last channel = tubule mask
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                os.path.join(output_dir, os.path.basename(path))
            )
            # Collect contours for GeoJSON overlay
            try:
                from tools._shared.geojson import mask_to_contour_features, parse_patch_coords

                ox, oy = parse_patch_coords(os.path.basename(path))
                feats = mask_to_contour_features(
                    mask, ox, oy,
                    properties={"class": "tubule", "patch": os.path.basename(path)},
                )
                geojson_features.extend(feats)
            except Exception:
                pass
        except Exception as e:
            logger.warning("Error on %s: %s", path, e)

    # Save aggregated GeoJSON overlay
    if geojson_features:
        try:
            from tools._shared.geojson import save_feature_collection

            save_feature_collection(
                geojson_features,
                os.path.join(output_dir, "tubule_overlay.geojson"),
                tool="tubules",
            )
            logger.info("Saved GeoJSON overlay (%d tubules)", len(geojson_features))
        except Exception as e:
            logger.warning("GeoJSON export failed (non-fatal): %s", e)


def find_image_dirs(input_dir, recursive):
    """Yield (image_paths, output_subdir) tuples."""
    input_dir = Path(input_dir)
    if recursive:
        for img_dir in sorted(input_dir.rglob("images")):
            if not img_dir.is_dir():
                continue
            images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            if images:
                rel = img_dir.relative_to(input_dir)
                yield [str(p) for p in images], str(rel)
    else:
        images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            yield [str(p) for p in images], ""


def main():
    parser = argparse.ArgumentParser(description="Tubule segmentation in histopathology images")
    parser.add_argument("--input_dir", required=True, help="Input patches directory")
    parser.add_argument("--output_dir", required=True, help="Output masks directory")
    parser.add_argument("--model_path", default=str(DEFAULT_MODEL), help="Model weights path")
    parser.add_argument("--recursive", action="store_true", help="Process subdirectories")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    args = parser.parse_args()

    device = get_device(args.device)
    gid = gpu_id(device)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gid) if gid >= 0 else ""

    logger.info("Loading model from %s", args.model_path)
    with CustomObjectScope({"tf": tf}):
        model = load_model_weight(args.model_path)

    for image_paths, rel_dir in find_image_dirs(args.input_dir, args.recursive):
        out = os.path.join(args.output_dir, rel_dir) if rel_dir else args.output_dir
        logger.info("Processing %d images -> %s", len(image_paths), out)
        segment_batch(model, image_paths, out)

    logger.info("Done")


if __name__ == "__main__":
    main()
