#!/usr/bin/env python3
"""
HoverNet Nuclei Segmentation — direct import (no subprocess).

Loads the model ONCE and processes all ROIs sequentially,
keeping the model in GPU memory between ROIs.
"""

import os
import sys
import json
import shutil
import logging
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).parent
HOVERNET_DIR = SCRIPT_DIR / "hover_net"
sys.path.insert(0, str(HOVERNET_DIR))

DEFAULT_MODEL_PATH = SCRIPT_DIR / "hovernet_fast_pannuke_type_tf2pytorch.tar"

try:
    from tools._shared.device import get_device, gpu_id
except ImportError:

    def get_device(r="auto"):
        import torch

        if r in ("cpu", "-1"):
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def gpu_id(d):
        if d == "cpu":
            return -1
        return int(d.split(":")[1]) if ":" in d else 0


logger = logging.getLogger("hovernet")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")


def _auto_batch_size():
    """Set batch size based on GPU VRAM and system RAM (whichever is tighter)."""
    batch = 16  # safe default
    try:
        import torch

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
            if vram_gb >= 40:
                batch = 64
            elif vram_gb >= 16:
                batch = 32
            elif vram_gb >= 8:
                batch = 16
            else:
                batch = 8
    except Exception:
        pass
    # Cap by system RAM — post-processing is CPU-heavy (~150MB per patch in batch)
    try:
        import psutil

        ram_gb = psutil.virtual_memory().available / 1e9
    except ImportError:
        ram_gb = os.sysconf(SC_PAGE_SIZE) * os.sysconf(SC_PHYS_PAGES) / 1e9
    ram_batch = max(8, int(ram_gb / 0.15))  # ~150MB per patch for post-proc
    return min(batch, ram_batch)


def _auto_workers():
    """Set workers to match available CPU cores."""
    try:
        return max(1, os.cpu_count() // 2)
    except Exception:
        return 4


def _prefilter_patches(roi_images_dir, min_tissue_fraction=0.3):
    """Pre-filter patches by tissue content. Returns path to filtered dir (or original if all pass).

    Skips patches that are mostly white/background (>70% white pixels).
    This avoids running expensive HoverNet inference on empty patches.
    """
    from PIL import Image
    import numpy as np
    import shutil
    import tempfile

    roi_images_dir = Path(roi_images_dir)
    patches = list(roi_images_dir.glob("*.png"))
    if not patches:
        return roi_images_dir, 0

    # Quick check: sample a few patches to see if filtering is needed
    sample = patches[: min(5, len(patches))]
    needs_filter = False
    for p in sample:
        img = np.array(Image.open(p))
        white_frac = np.mean(img > 220)
        if white_frac > (1 - min_tissue_fraction):
            needs_filter = True
            break

    if not needs_filter:
        return roi_images_dir, 0

    # Filter: create temp dir with only tissue-containing patches
    filtered_dir = roi_images_dir.parent / f"{roi_images_dir.name}_filtered"
    filtered_dir.mkdir(exist_ok=True)

    skipped = 0
    for p in patches:
        img = np.array(Image.open(p))
        white_frac = np.mean(img > 220)
        if white_frac > (1 - min_tissue_fraction):
            skipped += 1
        else:
            shutil.copy2(str(p), str(filtered_dir / p.name))

    if skipped > 0:
        logger.info(
            "Pre-filter: skipped %d/%d background patches (%.0f%%)",
            skipped,
            len(patches),
            100 * skipped / len(patches),
        )
        return filtered_dir, skipped
    else:
        shutil.rmtree(filtered_dir)
        return roi_images_dir, 0


def _create_infer_manager(model_path, nr_types=6, model_mode="fast", gpu="0"):
    """Create and return a HoverNet InferManager (loads model once)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    from infer.tile import InferManager

    method_args = {
        "method": {
            "model_args": {
                "nr_types": nr_types if nr_types > 0 else None,
                "mode": model_mode,
            },
            "model_path": str(model_path),
        },
        "type_info_path": (
            str(HOVERNET_DIR / "type_info.json")
            if (HOVERNET_DIR / "type_info.json").exists()
            else None
        ),
    }

    return InferManager(**method_args)


def _run_infer_on_roi(infer_manager, roi_images_dir, output_dir, batch_size, model_mode="fast"):
    """Run inference on a single ROI directory using an already-loaded model."""
    run_args = {
        "batch_size": batch_size,
        "nr_inference_workers": min(8, _auto_workers()),
        "nr_post_proc_workers": _auto_workers(),
        "input_dir": str(roi_images_dir),
        "output_dir": str(output_dir),
        "mem_usage": 0.05,  # fraction of available RAM for image caching (low to avoid OOM on shared nodes)
        "draw_dot": False,
        "save_qupath": False,
        "save_raw_map": False,
    }

    if model_mode == "fast":
        run_args["patch_input_shape"] = 256
        run_args["patch_output_shape"] = 164
    else:
        run_args["patch_input_shape"] = 270
        run_args["patch_output_shape"] = 80

    infer_manager.process_file_list(run_args)


TYPE_NAMES = {0: "other", 1: "neoplastic", 2: "inflammatory", 3: "connective", 4: "dead", 5: "epithelial"}


def _hovernet_json_to_geojson(json_path, image_name):
    """Convert HoverNet JSON nuclear contours to GeoJSON features."""
    import re
    from tools._shared.geojson import create_polygon_feature, parse_patch_coords

    with open(json_path, "r") as f:
        data = json.load(f)

    ox, oy = parse_patch_coords(image_name)
    features = []

    nuc_dict = data.get("nuc", {})
    for nuc_id, nuc_info in nuc_dict.items():
        contour = nuc_info.get("contour", [])
        if len(contour) < 3:
            continue
        pts = [(pt[0] + ox, pt[1] + oy) for pt in contour]
        nuc_type = nuc_info.get("type", 0)
        features.append(create_polygon_feature(pts, {
            "class": TYPE_NAMES.get(nuc_type, "unknown"),
            "type_id": nuc_type,
            "patch": image_name,
        }))

    return features


def convert_json_to_binary_mask(json_path, output_path, image_size=(256, 256)):
    """Convert HoverNet JSON output to binary mask PNG."""
    with open(json_path, "r") as f:
        data = json.load(f)

    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)

    if "nuc" in data:
        for nuc_id, nuc_info in data["nuc"].items():
            if "contour" in nuc_info:
                polygon = [tuple(pt) for pt in nuc_info["contour"]]
                if len(polygon) >= 3:
                    draw.polygon(polygon, fill=255)

    mask.save(output_path)


def run_hovernet_inference(
    patients_folder_path,
    output_base_dir=None,
    model_path=None,
    gpu_id="0",
    nr_types=6,
    model_mode="fast",
    batch_size=None,
    rois=None,
):
    """Run HoverNet on all patients. Loads model ONCE, processes all ROIs."""
    if batch_size is None:
        batch_size = _auto_batch_size()

    patients_folder_path = Path(patients_folder_path)
    output_base_dir = Path(output_base_dir) if output_base_dir else patients_folder_path
    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    if rois is None:
        rois = ["tumor", "periphery", "tissue"]

    if not model_path.exists():
        raise ValueError(f"Model not found: {model_path}")
    if not patients_folder_path.exists():
        raise ValueError(f"Patients folder not found: {patients_folder_path}")

    patients = [
        p for p in patients_folder_path.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    logger.info("Found %d patients, ROIs: %s", len(patients), rois)

    # Load model ONCE
    logger.info("Loading HoverNet model (batch_size=%d, gpu=%s)", batch_size, gpu_id)
    infer = _create_infer_manager(model_path, nr_types, model_mode, gpu_id)

    for patient_dir in patients:
        patient_name = patient_dir.name

        for roi in rois:
            roi_images = patient_dir / roi / "images"
            if not roi_images.exists() or not any(roi_images.iterdir()):
                continue

            hovernet_out = output_base_dir / patient_name / roi / "hovernet_results"
            cell_masks_dir = output_base_dir / patient_name / roi / "cell_masks"

            # Skip if already processed
            if cell_masks_dir.exists() and any(cell_masks_dir.glob("*.png")):
                n_existing = len(list(cell_masks_dir.glob("*.png")))
                n_expected = len(list(roi_images.glob("*.png")))
                if n_existing >= n_expected:
                    logger.info(
                        "%s/%s: already processed (%d masks)", patient_name, roi, n_existing
                    )
                    continue

            n_patches = len(list(roi_images.glob("*.png")))
            logger.info("%s/%s: running inference on %d patches", patient_name, roi, n_patches)

            hovernet_out.mkdir(parents=True, exist_ok=True)
            cell_masks_dir.mkdir(parents=True, exist_ok=True)

            try:
                filtered_dir, n_skipped = _prefilter_patches(roi_images)
                _run_infer_on_roi(infer, filtered_dir, hovernet_out, batch_size, model_mode)
                # Clean up filtered dir if created
                if filtered_dir != roi_images:
                    import shutil as _shutil

                    _shutil.rmtree(filtered_dir, ignore_errors=True)

                # Convert JSON to binary masks + collect GeoJSON features
                json_dir = hovernet_out / "json"
                geojson_features = []
                if json_dir.exists():
                    json_files = list(json_dir.glob("*.json"))
                    for json_file in json_files:
                        img_name = json_file.stem + ".png"
                        orig = roi_images / img_name
                        img_size = Image.open(orig).size if orig.exists() else (256, 256)
                        convert_json_to_binary_mask(json_file, cell_masks_dir / img_name, img_size)

                        # Collect nuclear contours for GeoJSON overlay
                        try:
                            geojson_features.extend(
                                _hovernet_json_to_geojson(json_file, img_name)
                            )
                        except Exception:
                            pass

                    logger.info("%s/%s: generated %d masks", patient_name, roi, len(json_files))

                # Save aggregated GeoJSON overlay for this ROI
                if geojson_features:
                    try:
                        from tools._shared.geojson import save_feature_collection

                        geojson_path = output_base_dir / patient_name / roi / "nuclei_overlay.geojson"
                        save_feature_collection(geojson_features, geojson_path, tool="hovernet")
                        logger.info("%s/%s: saved GeoJSON overlay (%d nuclei)", patient_name, roi, len(geojson_features))
                    except Exception as e:
                        logger.warning("GeoJSON export failed (non-fatal): %s", e)

                # Clean up large intermediate files
                for d in ["png", "mat"]:
                    p = hovernet_out / d
                    if p.exists():
                        shutil.rmtree(p)

            except Exception as e:
                logger.error("%s/%s failed: %s", patient_name, roi, e)
                continue

    logger.info("Done — all patients processed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HoverNet nuclei segmentation")
    parser.add_argument("--patients_folder_path", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--nr_types", type=int, default=6)
    parser.add_argument("--model_mode", default="fast", choices=["fast", "original"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--rois", nargs="+", default=None, choices=["tumor", "periphery", "tissue"])

    args = parser.parse_args()

    device = get_device(args.device)
    gid = str(gpu_id(device))

    run_hovernet_inference(
        patients_folder_path=args.patients_folder_path,
        output_base_dir=args.output_dir,
        model_path=args.model_path,
        gpu_id=gid,
        nr_types=args.nr_types,
        model_mode=args.model_mode,
        batch_size=args.batch_size,
        rois=args.rois,
    )
