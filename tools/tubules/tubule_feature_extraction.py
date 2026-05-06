#!/usr/bin/env python3
"""Tubule feature extraction — morphological and graph features from segmentation masks."""

import argparse
import logging
import os
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import Delaunay
from skimage import measure
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from tqdm import tqdm

logger = logging.getLogger("tubule_feat")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SKIP_DIRS = {"stroma_masks", "tumor_masks"}
IRREGULARITY_THRESHOLDS = [50, 60, 70, 80, 90]
MIN_CONTOUR_POINTS = 5
MIN_CENTROIDS_FOR_GRAPH = 4

FEATURE_COLUMNS = [
    "Image_File", "Percent_White_Area", "Total_Tubules",
    "Avg_Bounding_Box_Fraction", "Avg_Bounding_Ellipse_Fraction",
    "Num_Nodes", "Num_Edges", "Avg_Clustering", "Avg_Centrality", "Avg_Degree",
] + [f"Irregular_Count_{t}%" for t in IRREGULARITY_THRESHOLDS]


# --- Low-level helpers ---

def _watershed_split(mask, min_distance=20):
    """Separate merged tubules using watershed."""
    mask_bin = (mask > 0).astype(np.uint8)
    distance = ndi.distance_transform_edt(mask_bin)
    coords = peak_local_max(distance, min_distance=min_distance, labels=mask_bin)
    markers = np.zeros(distance.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    return watershed(-distance, markers, mask=mask_bin)


def _remove_small_contours(mask, perimeter_threshold=100):
    """Remove contours with perimeter below threshold."""
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(mask)
    for cnt in contours:
        if cv2.arcLength(cnt, closed=True) >= perimeter_threshold:
            cv2.drawContours(filtered, [cnt], -1, color=255, thickness=-1)
    return filtered


# --- Feature computation ---

def _compute_shape_features(contours, binary_mask):
    """Compute bounding box/ellipse fractions and irregularity counts."""
    bb_fracs, ell_fracs = [], []
    irregular = {t: 0 for t in IRREGULARITY_THRESHOLDS}

    for cnt in contours:
        if len(cnt) < MIN_CONTOUR_POINTS:
            continue

        # Contour area via mask
        cnt_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        cnt_area = np.sum(cnt_mask > 0)
        if cnt_area == 0:
            continue

        # Bounding box fraction
        _, _, bw, bh = cv2.boundingRect(cnt)
        bb_frac = cnt_area / (bw * bh) if bw * bh > 0 else 0
        bb_fracs.append(bb_frac)

        # Ellipse fraction
        ellipse = cv2.fitEllipse(cnt)
        ell_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        cv2.ellipse(ell_mask, ellipse, 255, thickness=cv2.FILLED)
        ell_frac = np.sum(cv2.bitwise_and(cnt_mask, ell_mask) > 0) / cnt_area
        ell_fracs.append(ell_frac)

        avg_frac = (bb_frac + ell_frac) / 2
        for t in IRREGULARITY_THRESHOLDS:
            if avg_frac > t / 100.0:
                irregular[t] += 1

    return (
        np.mean(bb_fracs) if bb_fracs else 0,
        np.mean(ell_fracs) if ell_fracs else 0,
        irregular,
    )


def _compute_graph_features(binary_mask):
    """Compute Delaunay graph features from region centroids."""
    regions = measure.regionprops(measure.label(binary_mask))
    centroids = [r.centroid for r in regions if len(r.coords) > MIN_CONTOUR_POINTS]

    if len(centroids) < MIN_CENTROIDS_FOR_GRAPH:
        return 0, 0, 0, 0, 0

    tri = Delaunay(centroids)
    G = nx.Graph()
    G.add_nodes_from(range(len(centroids)))
    for s in tri.simplices:
        G.add_edges_from([(s[0], s[1]), (s[1], s[2]), (s[2], s[0])])

    centrality = nx.betweenness_centrality(G)
    degrees = [G.degree(n) for n in G.nodes()]

    return (
        G.number_of_nodes(),
        G.number_of_edges(),
        nx.average_clustering(G) if G.number_of_nodes() > 1 else 0,
        np.mean(list(centrality.values())) if centrality else 0,
        np.mean(degrees) if degrees else 0,
    )


# --- Per-image processing ---

def process_image(image_path, min_distance=20, perimeter_threshold=100):
    """Extract all features from a single tubule mask image."""
    fname = os.path.basename(image_path)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read: {image_path}")

    _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    labels = _watershed_split(mask, min_distance)
    binary = _remove_small_contours(np.where(labels > 0, 255, 0).astype(np.uint8), perimeter_threshold)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        result = {k: 0 for k in FEATURE_COLUMNS}
        result["Image_File"] = fname
        return result

    avg_bb, avg_ell, irregular = _compute_shape_features(contours, binary)
    n_nodes, n_edges, clustering, centrality, degree = _compute_graph_features(binary)

    return {
        "Image_File": fname,
        "Percent_White_Area": np.sum(binary > 0) / binary.size * 100,
        "Total_Tubules": len(contours),
        "Avg_Bounding_Box_Fraction": avg_bb,
        "Avg_Bounding_Ellipse_Fraction": avg_ell,
        "Num_Nodes": n_nodes,
        "Num_Edges": n_edges,
        "Avg_Clustering": clustering,
        "Avg_Centrality": centrality,
        "Avg_Degree": degree,
        **{f"Irregular_Count_{t}%": irregular[t] for t in IRREGULARITY_THRESHOLDS},
    }


# --- Directory processing ---

def find_masks(input_dir, recursive):
    """Find mask image files."""
    input_dir = Path(input_dir)
    if recursive:
        return sorted(
            p for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            and not any(sd in p.parts for sd in SKIP_DIRS)
        )
    return sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    parser = argparse.ArgumentParser(description="Extract features from tubule segmentation masks")
    parser.add_argument("--input_dir", required=True, help="Directory of tubule masks")
    parser.add_argument("--output_csv", required=True, help="Output CSV path")
    parser.add_argument("--min_distance", type=int, default=20, help="Watershed min distance")
    parser.add_argument("--perimeter_threshold", type=int, default=100, help="Min contour perimeter")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--single_image", default=None, help="Process single image only")
    args = parser.parse_args()

    if args.single_image:
        path = os.path.join(args.input_dir, args.single_image)
        features = process_image(path, args.min_distance, args.perimeter_threshold)
        df = pd.DataFrame([features])
    else:
        masks = find_masks(args.input_dir, args.recursive)
        if not masks:
            logger.error("No masks found in %s", args.input_dir)
            return
        logger.info("Processing %d masks", len(masks))
        rows = []
        for p in tqdm(masks, desc="Extracting features"):
            try:
                rows.append(process_image(str(p), args.min_distance, args.perimeter_threshold))
            except Exception as e:
                logger.warning("Error on %s: %s", p.name, e)
        df = pd.DataFrame(rows)

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    logger.info("Saved %d rows to %s", len(df), args.output_csv)


if __name__ == "__main__":
    main()
