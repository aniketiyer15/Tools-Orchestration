#!/usr/bin/env python3
"""Collagen fiber orientation disorder (CFOD) feature extraction.

Extracts collagen fiber masks using BIF features, then computes
orientation disorder metrics at multiple window sizes.
"""

import argparse
import json
import logging
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage import measure, morphology

from dependencies.computeBIFs import compute_bifs as computeBIFs
from dependencies.disorder_feat_extract import contrast_entropy as disorder_feat_extract

logger = logging.getLogger("collagen")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

# --- BIF model hyperparameters ---
WIN_SIZES = [200, 300, 400, 500, 600, 700, 800, 900, 1000]
FILTER_SCALE = 3
ORIENT_COOCCUR_SCHEME = 1
FEATURE_DESCRIPTOR = 5
ORIENT_BIN_INTERVAL = 10
ORIENT_NUM = 19
EPSILON = 0.0
FRAGMENT_THRESH = 30
MIN_STROMA_FRACTION = 0.10
MIN_FIBERS_IN_WINDOW = 5


# --- Single patch processing ---

def extract_collagen_mask(patch_rgb, stroma_mask):
    """Extract collagen fiber mask from a patch using BIF features.

    Args:
        patch_rgb: RGB image array (H, W, 3).
        stroma_mask: Binary stroma mask (H, W), same size as patch.

    Returns:
        Binary collagen mask (H, W).
    """
    # Resize stroma mask if needed
    if stroma_mask.shape != patch_rgb.shape[:2]:
        stroma_mask = cv2.resize(stroma_mask, (patch_rgb.shape[1], patch_rgb.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)

    bifs, _ = computeBIFs(patch_rgb, FILTER_SCALE, EPSILON, 1)
    collagen = (bifs == FEATURE_DESCRIPTOR) * stroma_mask
    collagen = morphology.remove_small_objects(collagen.astype(bool), min_size=FRAGMENT_THRESH)
    return collagen.astype(np.uint8)


def extract_fiber_properties(collagen_mask):
    """Extract centroid, orientation, and area of each collagen fiber.

    Returns:
        Tuple of (centers, orientations_binned, areas) as numpy arrays.
        Returns (None, None, None) if no fibers found.
    """
    labeled = measure.label(collagen_mask)
    props = measure.regionprops_table(labeled, properties=("centroid", "orientation", "area"))

    if len(props["area"]) == 0:
        return None, None, None

    centers = np.array([props["centroid-1"], props["centroid-0"]]).T
    orientations = np.degrees(np.array(props["orientation"]))
    orient_binned = np.round(orientations / ORIENT_BIN_INTERVAL) + 9
    return centers, orient_binned, props["area"]


def compute_cfod_for_window_size(collagen_mask, centers, orient_binned, areas, win_size):
    """Compute CFOD contrast-entropy for a single window size.

    Returns:
        Flattened contrast-entropy values as a list.
    """
    step_size = win_size // 2
    h, w = collagen_mask.shape
    values = []

    for win_x in range(0, w - win_size + 1, step_size):
        for win_y in range(0, h - win_size + 1, step_size):
            in_window = np.where(
                (centers[:, 0] >= win_x) & (centers[:, 0] < win_x + win_size) &
                (centers[:, 1] >= win_y) & (centers[:, 1] < win_y + win_size)
            )[0]

            if len(in_window) >= MIN_FIBERS_IN_WINDOW:
                feats = disorder_feat_extract(
                    orient_binned[in_window], areas[in_window],
                    ORIENT_NUM, ORIENT_COOCCUR_SCHEME,
                )
                if feats is not None:
                    ce = list(feats.values())[4]  # contrast-entropy is index 4
                    values.append(ce)

    return values


# --- Patient-level processing ---

def process_patient(patient_dir, save_dir, patch_type):
    """Process all patches for a single patient and ROI type.

    Args:
        patient_dir: Path to patient directory.
        save_dir: Path to save output.
        patch_type: ROI type ("tumor" or "periphery").

    Returns:
        Feature dict with CFOD values per window size, or None if skipped.
    """
    patient = os.path.basename(patient_dir)
    patches_dir = os.path.join(patient_dir, patch_type, "images")
    stroma_dir = os.path.join(patient_dir, patch_type, "stroma_masks")
    mask_out_dir = os.path.join(save_dir, patient, patch_type, "collagen_mask")
    feat_out_dir = os.path.join(save_dir, patient, patch_type, "cfod_features")

    # Skip if already processed
    if os.path.exists(os.path.join(feat_out_dir, "cfod_features.json")):
        logger.info("Skipping %s (already processed)", patient)
        return None

    if not os.path.isdir(patches_dir):
        logger.warning("No patches directory for %s", patient)
        return None

    patches = [f for f in os.listdir(patches_dir) if os.path.isfile(os.path.join(patches_dir, f))]
    if not patches:
        logger.warning("No patches for %s", patient)
        return None

    os.makedirs(mask_out_dir, exist_ok=True)
    os.makedirs(feat_out_dir, exist_ok=True)

    feature_dict = {"patient": patient}
    for ws in WIN_SIZES:
        feature_dict[f"cfod_{ws}"] = []

    for fname in patches:
        patch_path = os.path.join(patches_dir, fname)
        stroma_path = os.path.join(stroma_dir, fname)

        if not os.path.exists(stroma_path):
            continue

        # Load images
        stroma_mask = cv2.imread(stroma_path, cv2.IMREAD_GRAYSCALE)
        patch_bgr = cv2.imread(patch_path)
        if stroma_mask is None or patch_bgr is None:
            continue

        stroma_mask = (stroma_mask > 0).astype(np.uint8)
        patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)

        # Extract collagen mask
        collagen = extract_collagen_mask(patch_rgb, stroma_mask)
        mask_name = os.path.splitext(fname)[0] + "_collagen_mask.png"
        Image.fromarray(collagen).save(os.path.join(mask_out_dir, mask_name))

        # Extract fiber properties
        centers, orient_binned, areas = extract_fiber_properties(collagen)
        if centers is None:
            continue

        # Compute CFOD for each window size
        for ws in WIN_SIZES:
            values = compute_cfod_for_window_size(collagen, centers, orient_binned, areas, ws)
            feature_dict[f"cfod_{ws}"].append(values)

    # Save raw features
    with open(os.path.join(feat_out_dir, "cfod_features.json"), "w") as f:
        json.dump(feature_dict, f)

    logger.info("Processed %s/%s: %d patches", patient, patch_type, len(patches))
    return feature_dict


def run_pipeline(patients_folder, save_path, patch_type):
    """Run CFOD extraction for all patients."""
    patients = sorted(
        d for d in os.listdir(patients_folder)
        if os.path.isdir(os.path.join(patients_folder, d))
    )
    logger.info("Processing %d patients for %s", len(patients), patch_type)

    for patient in patients:
        try:
            process_patient(os.path.join(patients_folder, patient), save_path, patch_type)
        except Exception as e:
            logger.error("Error processing %s: %s", patient, e)


# --- Aggregation ---

STAT_FUNCS = {
    "mean": np.mean, "max": np.max, "std": np.std,
    "min": np.min, "median": np.median,
    "skewness": lambda x: pd.Series(x).skew(),
    "kurtosis": lambda x: pd.Series(x).kurtosis(),
}


def aggregate_features(patients_folder, patch_type):
    """Aggregate per-patch CFOD features into per-patient statistics."""
    rows = []

    for patient in sorted(os.listdir(patients_folder)):
        feat_path = os.path.join(patients_folder, patient, patch_type, "cfod_features", "cfod_features.json")
        if not os.path.exists(feat_path):
            continue

        with open(feat_path) as f:
            cfod = json.load(f)

        row = {"patient": cfod.get("patient", patient)}

        for key in cfod:
            if key == "patient" or not cfod[key]:
                continue
            win = key.replace("cfod_", "")
            flat = [v for patch_vals in cfod[key] for v in patch_vals if patch_vals]
            if not flat:
                continue

            for stat_name, stat_fn in STAT_FUNCS.items():
                row[f"{patch_type}_{stat_name}_{win}"] = float(stat_fn(flat))

        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = os.path.join(patients_folder, f"{patch_type}_cfod_features.csv")
    df.to_csv(out_path, index=False)
    logger.info("Saved %s features to %s", patch_type, out_path)
    return df


# --- Main ---

def main():
    parser = argparse.ArgumentParser(description="Collagen fiber orientation disorder feature extraction")
    parser.add_argument("--patients_folder_path", required=True, help="Path to patients folder")
    parser.add_argument("--save_path", required=True, help="Path to save output features")
    args = parser.parse_args()

    # Extract features for each ROI
    for roi in ["tumor", "periphery"]:
        run_pipeline(args.patients_folder_path, args.save_path, roi)
        aggregate_features(args.patients_folder_path, roi)

    # Merge tumor + periphery features
    tumor_df = pd.read_csv(os.path.join(args.patients_folder_path, "tumor_cfod_features.csv"))
    peri_df = pd.read_csv(os.path.join(args.patients_folder_path, "periphery_cfod_features.csv"))
    merged = pd.merge(tumor_df, peri_df, on="patient", how="left")
    merged.to_csv(os.path.join(args.patients_folder_path, "cfod_features.csv"), index=False)
    logger.info("Merged features saved to cfod_features.csv")


if __name__ == "__main__":
    main()
