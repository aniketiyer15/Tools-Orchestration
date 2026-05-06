"""Coordinate-based WSI patch reader — read patches on-the-fly from coordinates."""

import json
import logging
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def iter_patches(
    wsi_path: str,
    coords_geojson: str,
    roi_filter: str = None,
    patch_size: int = None,
) -> Iterator[Tuple[np.ndarray, dict]]:
    """Iterate over patches from a WSI using GeoJSON coordinates.

    Args:
        wsi_path: Path to the WSI file (.svs, .ndpi, etc.)
        coords_geojson: Path to coordinates GeoJSON from patch_extraction.
        roi_filter: If set, only yield patches with this label (e.g. "tumor").
        patch_size: Override patch size (default: read from GeoJSON geometry).

    Yields:
        (patch_array, properties) tuples.
        patch_array: RGB numpy array (H, W, 3).
        properties: GeoJSON properties dict for this patch.
    """
    import openslide

    slide = openslide.OpenSlide(wsi_path)
    features = json.loads(Path(coords_geojson).read_text()).get("features", [])

    for feature in features:
        props = feature.get("properties", {})

        # Filter by ROI
        if roi_filter and props.get("label") != roi_filter:
            continue

        # Extract coordinates from geometry
        coords = feature["geometry"]["coordinates"][0]
        x = int(coords[0][0])
        y = int(coords[0][1])

        # Determine patch size from geometry or override
        if patch_size:
            size = patch_size
        else:
            x2 = int(coords[1][0])
            size = x2 - x

        # Read patch from WSI
        try:
            patch = slide.read_region((x, y), 0, (size, size)).convert("RGB")
            yield np.array(patch), props
        except Exception as e:
            logger.warning("Error reading patch at (%d, %d): %s", x, y, e)

    slide.close()


def get_patch_coords(coords_geojson: str, roi_filter: str = None) -> list:
    """Get list of (x, y, patch_size, properties) from a coordinates GeoJSON.

    Useful when you need coordinates without reading the WSI.
    """
    features = json.loads(Path(coords_geojson).read_text()).get("features", [])
    result = []

    for feature in features:
        props = feature.get("properties", {})
        if roi_filter and props.get("label") != roi_filter:
            continue

        coords = feature["geometry"]["coordinates"][0]
        x = int(coords[0][0])
        y = int(coords[0][1])
        x2 = int(coords[1][0])
        size = x2 - x
        result.append((x, y, size, props))

    return result
