"""Extract CTransPath features from SVS whole-slide images.

Adapted from Path2Space 1main_feature_extraction_TCGA.py (inference only).
"""

import logging
import os
from pathlib import Path

import numpy as np
import openslide
from PIL import Image

from .func.utils_preprocessing import evaluate_tile, init_random_seed, tiles2features
from .func.utils_color_norm import macenko_normalizer

logger = logging.getLogger("path2space.feature_extraction")


def extract_features(
    slide_path: str,
    ctranspath_weights: str,
    device: str = "cpu",
    batch_size: int = 128,
    mag_selected: int = 20,
    st_tile_size: int = 224,
    save_mask: bool = False,
    output_dir: str = None,
) -> list:
    """Extract CTransPath features from a single SVS slide.

    Args:
        slide_path: Path to the .svs file.
        ctranspath_weights: Path to ctranspath.pth weights.
        device: PyTorch device string.
        batch_size: Batch size for CTransPath inference.
        mag_selected: Target magnification (default 20x).
        st_tile_size: Tile size in pixels at target magnification.
        save_mask: Whether to save tile mask visualization as PDF.
        output_dir: Directory for mask PDF (required if save_mask=True).

    Returns:
        List of (tile_name, 768-dim numpy array) tuples.
    """
    init_random_seed(42)
    color_norm = macenko_normalizer()

    slide_name = Path(slide_path).stem
    slide = openslide.OpenSlide(slide_path)

    # Get microns per pixel
    try:
        mpp_x = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
    except (KeyError, ValueError):
        mpp_x = 0.2485  # default

    # Calculate tile size at level 0
    tile_size0 = round(st_tile_size * 0.71 / mpp_x / 16) * 16

    # Get magnification
    mag_assumed = 40
    if openslide.PROPERTY_NAME_OBJECTIVE_POWER in slide.properties:
        mag_max = int(slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
    else:
        logger.warning("Magnification not found, assuming %dx", mag_assumed)
        mag_max = mag_assumed

    downsampling = max(1, mag_max // mag_selected)
    tile_size = tile_size0 // downsampling

    # Get slide dimensions
    px0, py0 = slide.level_dimensions[0]
    n_rows = py0 // tile_size0
    n_cols = px0 // tile_size0
    logger.info(
        "Slide %s: %dx%d, tile_size0=%d, grid=%dx%d (%d tiles)",
        slide_name,
        px0,
        py0,
        tile_size0,
        n_rows,
        n_cols,
        n_rows * n_cols,
    )

    # Process tiles
    tiles_list = []
    tile_names_list = []

    for row in range(n_rows):
        if row % 10 == 0:
            logger.info("Processing row %d/%d", row, n_rows)
        for col in range(n_cols):
            tile = slide.read_region(
                (col * tile_size0, row * tile_size0), level=0, size=(tile_size0, tile_size0)
            )
            tile = tile.convert("RGB")

            if tile.size != (tile_size0, tile_size0):
                continue

            tile = tile.resize((tile_size, tile_size))

            if not evaluate_tile(np.array(tile)):
                continue

            try:
                tile_norm = Image.fromarray(color_norm.transform(np.array(tile)))
            except Exception:
                logger.debug(
                    "Stain normalization failed for row=%d col=%d, using raw tile", row, col
                )
                tile_norm = tile

            x_min, y_min = col * tile_size0, row * tile_size0
            tile_name = f"{slide_name}_{x_min}_{y_min}"

            tiles_list.append(tile_norm)
            tile_names_list.append(tile_name)

    slide.close()
    logger.info("Selected %d/%d tiles with tissue", len(tiles_list), n_rows * n_cols)

    if not tiles_list:
        logger.warning("No tiles passed quality filter for %s", slide_name)
        return []

    # Extract features
    logger.info("Extracting CTransPath features (batch_size=%d, device=%s)", batch_size, device)
    features = tiles2features(tiles_list, ctranspath_weights, batch_size, device)

    # Build result
    tile_features_list = list(zip(tile_names_list, features))

    # Optional mask visualization
    if save_mask and output_dir:
        _save_mask_pdf(
            slide_path, tile_names_list, tile_size0, n_rows, n_cols, output_dir, slide_name
        )

    return tile_features_list


def _save_mask_pdf(slide_path, tile_names, tile_size0, n_rows, n_cols, output_dir, slide_name):
    """Save a PDF showing which tiles were selected."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mask_dir = os.path.join(output_dir, "mask")
        os.makedirs(mask_dir, exist_ok=True)

        # Build a simple binary mask
        selected = set()
        for name in tile_names:
            parts = name.rsplit("_", 2)
            if len(parts) >= 3:
                selected.add((int(parts[-2]), int(parts[-1])))

        mask = np.ones((n_rows, n_cols), dtype=np.uint8) * 255
        for x_min, y_min in selected:
            col = x_min // tile_size0
            row = y_min // tile_size0
            if 0 <= row < n_rows and 0 <= col < n_cols:
                mask[row, col] = 0

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(mask, cmap="gray")
        ax.set_title(f"{slide_name}: {len(tile_names)}/{n_rows * n_cols} tiles selected")
        plt.tight_layout()
        plt.savefig(os.path.join(mask_dir, f"{slide_name}.pdf"), format="pdf", dpi=50)
        plt.close(fig)
    except Exception as e:
        logger.warning("Failed to save mask PDF: %s", e)
