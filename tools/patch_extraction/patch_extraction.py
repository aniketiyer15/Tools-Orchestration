#!/usr/bin/env python3
"""WSI patch extractor — segments tissue, classifies tumor/stroma, extracts ROI patches."""

import argparse
import logging
import os
import re

import cv2
import numpy as np
import openslide
import torch
from PIL import Image, ImageDraw
from skimage import morphology

import misc.deeplabv3_loader as model_loader
from misc.cedrick_model_utils import classify_unet_gpu

try:
    from tools._shared.output import make_patch_feature, save_geojson
except ImportError:
    import json as _json
    def make_patch_feature(x, y, ps, tool, label, **kw):
        return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[x,y],[x+ps,y],[x+ps,y+ps],[x,y+ps],[x,y]]]}, "properties": {"tool": tool, "label": label, **kw}}
    def save_geojson(features, path, **kw):
        from pathlib import Path as P
        P(path).parent.mkdir(parents=True, exist_ok=True)
        P(path).write_text(_json.dumps({"type": "FeatureCollection", "features": features}))
        return str(path)

try:
    from tools._shared.device import get_device, gpu_id
except ImportError:
    def get_device(r="auto"):
        import torch
        if r in ("cpu", "-1"): return "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    def gpu_id(d):
        return int(d.split(":")[1]) if ":" in d else (-1 if d == "cpu" else 0)

logger = logging.getLogger("patch_extraction")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

# --- Constants ---
TISSUE_FRACTION_THRESH = 0.05
TUMOR_FRACTION_THRESH = 0.02
PERIPHERY_OVERLAP_THRESH = 0.02
CLASSIFY_BATCH_SIZE = 64
CLASSIFY_PATCH_SIZE = 256
VIS_FACTOR = 16
ROI_SUBDIRS = [
    "tumor/images", "tumor/tumor_masks", "tumor/stroma_masks",
    "tissue/images", "tissue/stroma_masks",
    "periphery/images", "periphery/stroma_masks",
]
LABEL_COLORS = {
    "tumor": "rgba(255, 50, 50, 0.35)",
    "tissue": "rgba(50, 200, 50, 0.25)",
    "periphery": "rgba(255, 200, 0, 0.3)",
}

def _parse_patch_coords(filename):
    """Extract (x, y) coordinates from a patch filename like 'patient_1024_2048.png'."""
    nums = list(map(int, re.findall(r"(\d+)", filename)))
    return (nums[-2], nums[-1]) if len(nums) >= 2 else (0, 0)


# --- Model ---

def load_model(checkpoint_path):
    """Load DeepLabV3 segmentation model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["gpuid"] = gpu_id(get_device())
    model, device, _ = model_loader.load_model(checkpoint)
    model.load_state_dict(checkpoint["model_dict"])
    model.eval()
    model = model.to(device, memory_format=torch.channels_last)
    n_classes = checkpoint.get("n_classes", 3)
    return model, device, n_classes


# --- Image utilities ---

def get_tissue_mask(thumbnail, sat_thresh=10):
    """Create binary tissue mask from thumbnail using saturation thresholding."""
    hsv = cv2.cvtColor(np.array(thumbnail), cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 1] > sat_thresh).astype(np.uint8) * 255


def classify_patch(patch_np, model, device, n_classes):
    """Run tumor/stroma classification on a single patch."""
    seg = classify_unet_gpu(
        torch.Tensor(patch_np), model, device,
        n_classes=n_classes, batch_size=CLASSIFY_BATCH_SIZE,
        patch_size=CLASSIFY_PATCH_SIZE, num_workers=0, class_output="color",
    )
    return (seg == 255).astype(np.uint8) * 255, (seg == 127).astype(np.uint8) * 255


def get_tissue_origin(tissue_mask, vis_factor):
    """Find the top-left corner of tissue in full-resolution coordinates."""
    contours, _ = cv2.findContours(tissue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    all_pts = np.vstack(contours).squeeze()
    return int(all_pts[:, 0].min()) * vis_factor, int(all_pts[:, 1].min()) * vis_factor


# --- Patch extraction ---

def find_valid_coords(tissue_mask, min_x, min_y, W, H, patch_size, stride, vis_factor):
    """Find patch coordinates that overlap with tissue."""
    coords = []
    for x in range(min_x, W - patch_size + 1, stride):
        for y in range(min_y, H - patch_size + 1, stride):
            x0, y0 = x // vis_factor, y // vis_factor
            x1, y1 = (x + patch_size) // vis_factor, (y + patch_size) // vis_factor
            if np.mean(tissue_mask[y0:y1, x0:x1] > 0) > TISSUE_FRACTION_THRESH:
                coords.append((x, y))
    return coords


def extract_and_classify_patches(slide, valid_coords, model, device, n_classes, out_base, patient, patch_size):
    """Extract patches from WSI, classify, and save to appropriate ROI directories."""
    tumor_coords, tissue_coords = [], []

    for x, y in valid_coords:
        try:
            patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
        except Exception as e:
            logger.warning("Error reading patch at (%d, %d): %s", x, y, e)
            continue

        tumor_mask, stroma_mask = classify_patch(np.array(patch), model, device, n_classes)
        fname = f"{patient}_{x}_{y}.png"

        if np.mean(tumor_mask > 0) > TUMOR_FRACTION_THRESH:
            tumor_coords.append((x, y))
            patch.save(os.path.join(out_base, "tumor", "images", fname))
            Image.fromarray(tumor_mask).save(os.path.join(out_base, "tumor", "tumor_masks", fname))
            Image.fromarray(stroma_mask).save(os.path.join(out_base, "tumor", "stroma_masks", fname))
        else:
            tissue_coords.append((x, y))
            patch.save(os.path.join(out_base, "tissue", "images", fname))
            Image.fromarray(stroma_mask).save(os.path.join(out_base, "tissue", "stroma_masks", fname))

    return tumor_coords, tissue_coords


# --- Stitching and periphery ---

def stitch_tumor_masks(patient_dir, slide_dims, patch_size, vis_factor):
    """Stitch individual tumor masks into a low-res stitched mask.

    Args:
        slide_dims: (width, height) of the original slide.
    """
    mask_dir = os.path.join(patient_dir, "tumor", "tumor_masks")
    W, H = slide_dims
    stitched = np.zeros((H // vis_factor, W // vis_factor), dtype=np.uint8)

    for fname in os.listdir(mask_dir):
        x, y = _parse_patch_coords(fname)
        m = np.array(Image.open(os.path.join(mask_dir, fname)))
        mh, mw = m.shape[0] // vis_factor, m.shape[1] // vis_factor
        m_resized = np.array(Image.fromarray(m).resize((mw, mh)))
        xi, yi = x // vis_factor, y // vis_factor
        stitched[yi:yi + mh, xi:xi + mw] = np.maximum(stitched[yi:yi + mh, xi:xi + mw], m_resized)

    Image.fromarray((stitched > 0).astype(np.uint8) * 255).save(
        os.path.join(patient_dir, "restitched_mask.png")
    )
    return stitched


def compute_periphery_mask(stitched):
    """Compute periphery region by dilating the tumor mask."""
    k = max(stitched.shape[0], stitched.shape[1]) // 100
    k = max(k, 1)

    kernel_small = np.ones((k // 10 or 1, k // 10 or 1), np.uint8)
    stitched = cv2.dilate(stitched, kernel_small, iterations=1)
    stitched = morphology.remove_small_objects(stitched.astype(bool), min_size=k).astype(np.uint8) * 255

    kernel_large = np.ones((k, k), np.uint8)
    dilated = cv2.dilate(stitched, kernel_large, iterations=2)
    periphery = ((dilated > 0) & (stitched == 0)).astype(np.uint8) * 255
    return stitched, periphery


def move_periphery_patches(out_base, periphery_mask, patch_size, vis_factor):
    """Move tissue patches that overlap with periphery to the periphery directory."""
    peri_coords = []
    img_dir = os.path.join(out_base, "tissue", "images")
    peri_dir = os.path.join(out_base, "periphery", "images")

    for fname in os.listdir(img_dir):
        x, y = _parse_patch_coords(fname)
        x0, y0 = x // vis_factor, y // vis_factor
        x1, y1 = (x + patch_size) // vis_factor, (y + patch_size) // vis_factor

        if np.mean(periphery_mask[y0:y1, x0:x1] > 0) > PERIPHERY_OVERLAP_THRESH:
            peri_coords.append((x, y))
            os.rename(os.path.join(img_dir, fname), os.path.join(peri_dir, fname))
            stroma_src = os.path.join(out_base, "tissue", "stroma_masks", fname)
            stroma_dst = os.path.join(out_base, "periphery", "stroma_masks", fname)
            if os.path.exists(stroma_src):
                os.rename(stroma_src, stroma_dst)

    return peri_coords


# --- Visualization ---

def draw_boxes(thumbnail, tumor_coords, tissue_coords, peri_coords, patch_size, vis_factor, save_path):
    """Draw colored bounding boxes on thumbnail for each ROI type."""
    draw = ImageDraw.Draw(thumbnail)
    for color, coords in [("yellow", tissue_coords), ("green", peri_coords), ("red", tumor_coords)]:
        for x, y in coords:
            xy = [(x // vis_factor, y // vis_factor),
                  ((x + patch_size) // vis_factor, (y + patch_size) // vis_factor)]
            draw.rectangle(xy, outline=color, width=4)
    thumbnail.save(save_path)


# --- Main pipeline ---

def process_wsi(wsi_path, output_base, model, device, n_classes, patch_size, stride):
    """Process a single whole-slide image end-to-end."""
    slide = openslide.OpenSlide(wsi_path)
    W, H = slide.dimensions
    patient = os.path.splitext(os.path.basename(wsi_path))[0]
    logger.info("Processing %s (%dx%d)", patient, W, H)

    out_base = os.path.join(output_base, patient)
    for sub in ROI_SUBDIRS:
        os.makedirs(os.path.join(out_base, sub), exist_ok=True)

    thumb = slide.get_thumbnail((W // VIS_FACTOR, H // VIS_FACTOR)).convert("RGB")
    tissue_mask = get_tissue_mask(thumb)
    min_x, min_y = get_tissue_origin(tissue_mask, VIS_FACTOR)

    valid_coords = find_valid_coords(tissue_mask, min_x, min_y, W, H, patch_size, stride, VIS_FACTOR)
    logger.info("Found %d valid patch coordinates", len(valid_coords))

    tumor_coords, tissue_coords = extract_and_classify_patches(
        slide, valid_coords, model, device, n_classes, out_base, patient, patch_size,
    )

    stitched = stitch_tumor_masks(out_base, (W, H), patch_size, VIS_FACTOR)
    _, periphery = compute_periphery_mask(stitched)
    Image.fromarray(periphery).save(os.path.join(out_base, "periphery_mask.png"))

    peri_coords = move_periphery_patches(out_base, periphery, patch_size, VIS_FACTOR)

    draw_boxes(thumb, tumor_coords, tissue_coords, peri_coords, patch_size, VIS_FACTOR,
               os.path.join(out_base, "boxes_summary.png"))

    # Save coordinates as GeoJSON for downstream tools and viewer overlay
    features = []
    for x, y in tumor_coords:
        features.append(make_patch_feature(x, y, patch_size, "patch_extraction", "tumor", color=LABEL_COLORS["tumor"]))
    for x, y in tissue_coords:
        features.append(make_patch_feature(x, y, patch_size, "patch_extraction", "tissue", color=LABEL_COLORS["tissue"]))
    for x, y in peri_coords:
        features.append(make_patch_feature(x, y, patch_size, "patch_extraction", "periphery", color=LABEL_COLORS["periphery"]))
    save_geojson(features, os.path.join(out_base, "coordinates.geojson"),
                 tool="patch_extraction", slide_id=patient)

    logger.info("Done: %d tumor, %d tissue, %d periphery patches (coordinates.geojson saved)",
                len(tumor_coords), len(tissue_coords), len(peri_coords))


def main():
    parser = argparse.ArgumentParser(description="WSI patch extractor and classifier")
    parser.add_argument("--input_dir", required=True, help="Folder with WSI files")
    parser.add_argument("--output_dir", default="./Output/Patches", help="Base output folder")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--patch_size", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=2048)
    args = parser.parse_args()

    model, device, n_classes = load_model(args.checkpoint)
    failed = []

    for fname in sorted(os.listdir(args.input_dir)):
        base = os.path.splitext(fname)[0]
        if os.path.exists(os.path.join(args.output_dir, base, "boxes_summary.png")):
            logger.info("Skipping %s (already processed)", base)
            continue
        try:
            process_wsi(
                os.path.join(args.input_dir, fname),
                args.output_dir, model, device, n_classes,
                args.patch_size, args.stride,
            )
        except Exception as e:
            logger.error("Failed processing %s: %s", fname, e)
            failed.append(base)

    if failed:
        with open(os.path.join(args.output_dir, "failed_patients.csv"), "w") as f:
            f.write("Failed_Patients\n")
            f.writelines(p + "\n" for p in failed)
        logger.warning("Failed patients (%d) saved to failed_patients.csv", len(failed))


if __name__ == "__main__":
    main()
