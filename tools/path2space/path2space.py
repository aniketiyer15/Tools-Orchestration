#!/usr/bin/env python3
"""Path2Space — predict spatial transcriptomics from H&E slides (inference only).

Pipeline:
  1. Feature extraction  — CTransPath (768-dim) from SVS tiles
  2. ST prediction       — MLP ensemble → ~14K gene expression per tile
  3. Spatial smoothing   — KDTree neighbor averaging
  4. Cell type fractions — (optional) TILs, Stromal, Epithelial
  5. SPAND analysis      — (optional) spatial autocorrelation per gene

Outputs CSV + GeoJSON for each slide.
"""

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent

# --- shared utilities (with fallback for standalone execution) ---
try:
    from tools._shared.device import get_device
    from tools._shared.log import setup_logger
    from tools._shared.output import make_patch_feature, save_geojson, value_to_color
except ImportError:
    # Standalone fallback
    def get_device(requested="auto"):
        import torch

        if requested in ("cpu", "-1"):
            return "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def setup_logger(name, level="INFO"):
        logger = logging.getLogger(name)
        if not logger.handlers:
            h = logging.StreamHandler(sys.stderr)
            h.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s"))
            logger.addHandler(h)
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        return logger

    make_patch_feature = None
    save_geojson = None
    value_to_color = None


# --- local imports (lazy to allow --help without all deps) ---
def _import_modules():
    from tools.path2space.feature_extraction import extract_features
    from tools.path2space.prediction import predict_st
    from tools.path2space.cell_type_prediction import predict_cell_type_fractions
    from tools.path2space.spand import compute_spand_top_genes

    return extract_features, predict_st, predict_cell_type_fractions, compute_spand_top_genes


logger = setup_logger("path2space")


# ---------------------------------------------------------------------------
# Spatial smoothing (extracted from Path2Space tutorial notebook)
# ---------------------------------------------------------------------------


def _parse_tile_coords(tile_names):
    """Extract (x, y) pixel coordinates from tile names like 'slide_xmin_ymin'."""
    coords = []
    for name in tile_names:
        parts = name.rsplit("_", 2)
        if len(parts) >= 3:
            coords.append((int(parts[-2]), int(parts[-1])))
        else:
            coords.append((0, 0))
    return np.array(coords)


def _normalize_to_grid(coords):
    """Convert pixel coordinates to grid indices for KDTree smoothing."""
    if len(coords) == 0:
        return coords
    unique_x = sorted(set(coords[:, 0]))
    unique_y = sorted(set(coords[:, 1]))
    x_map = {v: i for i, v in enumerate(unique_x)}
    y_map = {v: i for i, v in enumerate(unique_y)}
    return np.array([[x_map[c[0]], y_map[c[1]]] for c in coords])


def smooth_predictions(preds_df, tile_names, radius=2):
    """Smooth gene predictions using KDTree-based spatial averaging.

    For each tile, averages predictions from neighbors within `radius`
    grid units (rook/queen adjacency at higher radii).

    Args:
        preds_df: DataFrame of shape (n_tiles, n_genes).
        tile_names: List of tile name strings.
        radius: Smoothing radius in grid units (default 2).

    Returns:
        Smoothed DataFrame with added 'x' and 'y' columns.
    """
    coords = _parse_tile_coords(tile_names)
    grid_coords = _normalize_to_grid(coords)

    tree = KDTree(grid_coords)
    smoothed = preds_df.values.copy()

    for i in range(len(grid_coords)):
        neighbors = tree.query_ball_point(grid_coords[i], radius)
        if neighbors:
            smoothed[i] = preds_df.values[neighbors].mean(axis=0)

    result = pd.DataFrame(smoothed, columns=preds_df.columns, index=preds_df.index)
    result["x"] = coords[:, 0]
    result["y"] = coords[:, 1]
    return result


# ---------------------------------------------------------------------------
# GeoJSON output
# ---------------------------------------------------------------------------


def _build_geojson_features(smoothed_df, tile_size0, top_gene="mean_expression"):
    """Build GeoJSON patch features for WSI viewer overlay."""
    if make_patch_feature is None:
        return []

    features = []
    # Use mean expression across all genes as the heatmap value
    values = smoothed_df.drop(columns=["x", "y"], errors="ignore").mean(axis=1)
    if values.max() > 0:
        values = values / values.max()  # normalize to 0-1

    for idx, (tile_name, row) in enumerate(smoothed_df.iterrows()):
        x, y = int(row["x"]), int(row["y"])
        v = float(values.iloc[idx])
        color = value_to_color(v) if value_to_color else "rgba(255, 0, 0, 0.4)"

        feature = make_patch_feature(
            x,
            y,
            tile_size0,
            tool="path2space",
            label="gene_expression",
            value=v,
            color=color,
        )
        features.append(feature)

    return features


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_pipeline(args):
    """Execute the full Path2Space inference pipeline."""
    extract_features, predict_st, predict_cell_type_fractions, compute_spand_top_genes = (
        _import_modules()
    )

    device = get_device(args.device)
    logger.info("Using device: %s", device)

    patients_dir = Path(args.patients_folder_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load gene names
    logger.info("Loading gene file: %s", args.gene_file)
    with open(args.gene_file, "rb") as f:
        gene_df = pickle.load(f)
    if isinstance(gene_df, pd.DataFrame):
        genes = gene_df["gene"].tolist()
    elif isinstance(gene_df, pd.Series):
        genes = gene_df.tolist()
    else:
        genes = list(gene_df)
    logger.info("Loaded %d genes", len(genes))

    # Discover slides
    slide_extensions = {".svs", ".tif", ".tiff", ".ndpi"}
    slides = []
    if patients_dir.is_file() and patients_dir.suffix.lower() in slide_extensions:
        slides = [patients_dir]
    else:
        for ext in slide_extensions:
            slides.extend(patients_dir.rglob(f"*{ext}"))
    slides = sorted(set(slides))

    if not slides:
        logger.error("No slide files found in %s", patients_dir)
        sys.exit(1)
    logger.info("Found %d slides", len(slides))

    summary_rows = []

    for slide_path in slides:
        slide_name = slide_path.stem
        slide_out = output_dir / slide_name
        slide_out.mkdir(parents=True, exist_ok=True)
        logger.info("=" * 60)
        logger.info("Processing: %s", slide_name)

        # --- Stage 1: Feature extraction ---
        features_pkl = slide_out / "features.pkl"
        if features_pkl.exists():
            logger.info("Loading cached features from %s", features_pkl)
            with open(features_pkl, "rb") as f:
                features_list = pickle.load(f)
        else:
            features_list = extract_features(
                str(slide_path),
                args.ctranspath_weights,
                device=device,
                batch_size=args.batch_size,
            )
            with open(features_pkl, "wb") as f:
                pickle.dump(features_list, f)
            logger.info("Saved features to %s", features_pkl)

        if not features_list:
            logger.warning("No features extracted for %s, skipping", slide_name)
            continue

        # --- Stage 2: ST prediction ---
        logger.info("Predicting spatial transcriptomics (%d genes)", len(genes))
        preds_df = predict_st(
            features_list,
            args.models_dir,
            genes,
            device=device,
        )

        # --- Stage 3: Spatial smoothing ---
        logger.info("Smoothing predictions (radius=%d)", args.smoothing_radius)
        tile_names = [name for name, _ in features_list]
        smoothed_df = smooth_predictions(preds_df, tile_names, radius=args.smoothing_radius)

        # Save predictions CSV
        csv_path = slide_out / f"{slide_name}_predictions.csv"
        smoothed_df.to_csv(csv_path)
        logger.info("Saved predictions: %s", csv_path)

        # --- Stage 4a: Cell type fractions (optional) ---
        if args.cell_type_models_dir:
            logger.info("Predicting cell type fractions")
            try:
                gene_cols = [c for c in smoothed_df.columns if c not in ("x", "y")]
                ct_df = predict_cell_type_fractions(
                    args.cell_type_models_dir,
                    smoothed_df[gene_cols],
                )
                ct_df["x"] = smoothed_df["x"].values
                ct_df["y"] = smoothed_df["y"].values
                ct_csv = slide_out / f"{slide_name}_cell_types.csv"
                ct_df.to_csv(ct_csv)
                logger.info("Saved cell types: %s", ct_csv)
            except Exception as e:
                logger.warning("Cell type prediction failed: %s", e)

        # --- Stage 4b: SPAND analysis (top genes) ---
        spand_results = []
        try:
            gene_cols = [c for c in smoothed_df.columns if c not in ("x", "y")]
            # Sample genes for SPAND (too slow on all 14K)
            sample_genes = gene_cols[:100] if len(gene_cols) > 100 else gene_cols
            spand_results = compute_spand_top_genes(smoothed_df, sample_genes)
            if spand_results:
                spand_csv = slide_out / f"{slide_name}_spand.csv"
                pd.DataFrame(spand_results, columns=["gene", "spand"]).to_csv(
                    spand_csv,
                    index=False,
                )
                logger.info("Saved SPAND (top %d): %s", len(spand_results), spand_csv)
        except Exception as e:
            logger.warning("SPAND analysis failed: %s", e)

        # --- GeoJSON output ---
        if save_geojson is not None:
            # Estimate tile size from coordinates
            coords = _parse_tile_coords(tile_names)
            if len(coords) > 1:
                diffs = np.diff(sorted(set(coords[:, 0])))
                tile_size0 = int(np.min(diffs[diffs > 0])) if len(diffs[diffs > 0]) > 0 else 224
            else:
                tile_size0 = 224

            features = _build_geojson_features(smoothed_df, tile_size0)
            geojson_path = slide_out / f"{slide_name}_gene_expression.geojson"
            save_geojson(features, str(geojson_path), tool="path2space", slide_id=slide_name)
            logger.info("Saved GeoJSON: %s", geojson_path)

        # Summary row
        mean_expr = smoothed_df.drop(columns=["x", "y"], errors="ignore").mean().mean()
        top_spand_str = (
            "; ".join(f"{g}={v:.3f}" for g, v in spand_results[:5]) if spand_results else ""
        )
        summary_rows.append(
            {
                "slide_name": slide_name,
                "n_tiles": len(features_list),
                "n_genes": len(genes),
                "mean_expression": round(mean_expr, 4),
                "spand_top5": top_spand_str,
            }
        )

    # Save summary
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = output_dir / "path2space_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.info("Saved summary: %s", summary_path)

    logger.info("Done. Processed %d slides.", len(summary_rows))


def main():
    parser = argparse.ArgumentParser(
        description="Path2Space — predict spatial transcriptomics from H&E slides",
    )
    parser.add_argument(
        "--patients_folder_path",
        required=True,
        help="Directory containing SVS slides (or path to a single SVS file)",
    )
    parser.add_argument(
        "--models_dir",
        required=True,
        help="Directory with pre-trained regression models (result_<ik>_<il>/model_trained.pth)",
    )
    parser.add_argument(
        "--gene_file",
        required=True,
        help="Path to gene_file.pkl (gene names)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for predictions",
    )
    parser.add_argument(
        "--ctranspath_weights",
        default=str(SCRIPT_DIR / "models" / "ctranspath.pth"),
        help="Path to CTransPath model weights (default: %(default)s)",
    )
    parser.add_argument(
        "--cell_type_models_dir",
        default=None,
        help="Directory with cell type fraction models (optional)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, cuda (default: auto)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for feature extraction (default: 128)",
    )
    parser.add_argument(
        "--smoothing_radius",
        type=int,
        default=2,
        help="KDTree smoothing radius in grid units (default: 2)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("path2space").setLevel(logging.DEBUG)

    run_pipeline(args)


if __name__ == "__main__":
    main()
