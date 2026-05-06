"""GeoJSON generation for overlay visualization."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def create_bbox_feature(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    properties: Dict[str, Any] = None,
) -> Dict:
    """Create a GeoJSON Feature from a bounding box.

    Args:
        x1, y1, x2, y2: Bounding box coordinates.
        properties: Optional properties dict.

    Returns:
        GeoJSON Feature dict.
    """
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]],
        },
        "properties": properties or {},
    }


def create_polygon_feature(
    contour: List[Tuple[float, float]],
    properties: Dict[str, Any] = None,
) -> Dict:
    """Create a GeoJSON Feature from a polygon contour.

    Args:
        contour: List of (x, y) coordinate tuples. Will be auto-closed.
        properties: Optional properties dict.

    Returns:
        GeoJSON Feature dict.
    """
    coords = [list(pt) for pt in contour]
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [coords],
        },
        "properties": properties or {},
    }


def create_feature_collection(features: List[Dict], tool: str = "") -> Dict:
    """Wrap a list of GeoJSON Features into a FeatureCollection.

    Args:
        features: List of GeoJSON Feature dicts.
        tool: Tool name to tag in properties.

    Returns:
        GeoJSON FeatureCollection dict.
    """
    fc = {
        "type": "FeatureCollection",
        "features": features,
    }
    if tool:
        fc["properties"] = {"tool": tool}
    return fc


def save_feature_collection(features: List[Dict], path, tool: str = "") -> Path:
    """Save a GeoJSON FeatureCollection to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(create_feature_collection(features, tool), f)
    return path


def parse_patch_coords(filename: str) -> Tuple[int, int]:
    """Extract (x, y) WSI coordinates from a patch filename.

    Common patterns:
        patient_1024_2048.png → (1024, 2048)
        patch_x1024_y2048.png → (1024, 2048)
    """
    nums = list(map(int, re.findall(r"(\d+)", filename)))
    return (nums[-2], nums[-1]) if len(nums) >= 2 else (0, 0)


def mask_to_contour_features(
    mask,
    offset_x: int = 0,
    offset_y: int = 0,
    properties: Dict[str, Any] = None,
    min_area: int = 100,
) -> List[Dict]:
    """Convert a binary mask to GeoJSON polygon features via contour detection.

    Args:
        mask: 2D numpy array (binary or 0-255).
        offset_x, offset_y: WSI-space offset for this patch.
        properties: Extra properties for each feature.
        min_area: Minimum contour area to keep (filters noise).

    Returns:
        List of GeoJSON Feature dicts.
    """
    import cv2
    import numpy as np

    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8) if mask.max() <= 1.0 else mask.astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    features = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        # Simplify contour to reduce file size
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        pts = [(int(pt[0][0]) + offset_x, int(pt[0][1]) + offset_y) for pt in approx]
        if len(pts) >= 3:
            features.append(create_polygon_feature(pts, properties or {}))

    return features
