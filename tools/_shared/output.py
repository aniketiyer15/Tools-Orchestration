"""
Unified tool output spec — GeoJSON for spatial data, CSV for features.

Every tool that produces spatial outputs should use these helpers to generate
standardized GeoJSON that the WSI viewer can overlay directly.

GeoJSON Feature properties convention:
  - tool: str          — which tool produced this (e.g., "mitosis", "collagen")
  - type: str          — annotation type (e.g., "detection", "patch", "heatmap")
  - label: str         — classification label (e.g., "tumor", "mitosis", "high_cfod")
  - value: float       — numeric value for heatmaps (0-1 normalized)
  - color: str         — suggested rgba color for rendering
  - confidence: float  — detection confidence (0-1)
  - source_image: str  — original patch filename if applicable
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Color palettes for each tool/classification
COLORS = {
    # Patch classifications
    "tumor": "rgba(255, 0, 0, 0.3)",
    "tissue": "rgba(255, 255, 0, 0.2)",
    "periphery": "rgba(0, 255, 0, 0.3)",
    # Detections
    "mitosis": "rgba(0, 255, 0, 0.7)",
    "nucleus": "rgba(0, 100, 255, 0.5)",
    "lymphocyte": "rgba(255, 165, 0, 0.6)",
    # Heatmap extremes
    "heatmap_low": "rgba(0, 0, 255, 0.3)",
    "heatmap_high": "rgba(255, 0, 0, 0.6)",
    # Path2Space spatial transcriptomics
    "gene_expression": "rgba(255, 0, 0, 0.4)",
    "tils": "rgba(255, 165, 0, 0.5)",
    "stromal": "rgba(0, 200, 100, 0.5)",
    "epithelial": "rgba(128, 0, 255, 0.5)",
}


def make_patch_feature(
    x: int,
    y: int,
    patch_size: int,
    tool: str,
    label: str,
    value: float = None,
    color: str = None,
    extra_props: Dict[str, Any] = None,
) -> Dict:
    """Create a GeoJSON Feature for a rectangular patch region.

    Args:
        x, y: Top-left corner in WSI coordinates.
        patch_size: Patch width/height in pixels.
        tool: Tool name that produced this annotation.
        label: Classification label.
        value: Optional numeric value (for heatmaps).
        color: Optional color override.
        extra_props: Additional properties to include.

    Returns:
        GeoJSON Feature dict.
    """
    x2, y2 = x + patch_size, y + patch_size
    props = {
        "tool": tool,
        "type": "patch",
        "label": label,
        "color": color or COLORS.get(label, "rgba(128, 128, 128, 0.3)"),
    }
    if value is not None:
        props["value"] = value
    if extra_props:
        props.update(extra_props)

    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x, y], [x2, y], [x2, y2], [x, y2], [x, y]]],
        },
        "properties": props,
    }


def make_detection_feature(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tool: str,
    label: str,
    confidence: float = 1.0,
    color: str = None,
    extra_props: Dict[str, Any] = None,
) -> Dict:
    """Create a GeoJSON Feature for a detection bounding box.

    Args:
        x1, y1, x2, y2: Bounding box in WSI coordinates.
        tool: Tool name.
        label: Detection class.
        confidence: Detection confidence (0-1).
    """
    props = {
        "tool": tool,
        "type": "detection",
        "label": label,
        "confidence": confidence,
        "color": color or COLORS.get(label, "rgba(0, 255, 0, 0.7)"),
    }
    if extra_props:
        props.update(extra_props)

    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]],
        },
        "properties": props,
    }


def make_point_feature(
    x: float,
    y: float,
    tool: str,
    label: str,
    extra_props: Dict[str, Any] = None,
) -> Dict:
    """Create a GeoJSON Feature for a point annotation (e.g., nucleus centroid)."""
    props = {
        "tool": tool,
        "type": "point",
        "label": label,
        "color": COLORS.get(label, "rgba(255, 255, 255, 0.7)"),
    }
    if extra_props:
        props.update(extra_props)

    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [x, y]},
        "properties": props,
    }


def value_to_color(value: float, low_color=(0, 0, 255), high_color=(255, 0, 0), alpha=0.5) -> str:
    """Interpolate between two colors based on a 0-1 value. Returns rgba string."""
    v = max(0.0, min(1.0, value))
    r = int(low_color[0] + (high_color[0] - low_color[0]) * v)
    g = int(low_color[1] + (high_color[1] - low_color[1]) * v)
    b = int(low_color[2] + (high_color[2] - low_color[2]) * v)
    return f"rgba({r}, {g}, {b}, {alpha})"


def save_geojson(features: List[Dict], path: str, tool: str = "", slide_id: str = "") -> str:
    """Save a list of GeoJSON features as a FeatureCollection.

    Args:
        features: List of GeoJSON Feature dicts.
        path: Output file path.
        tool: Tool name (stored in collection metadata).
        slide_id: Slide identifier (stored in collection metadata).

    Returns:
        Path to the saved file.
    """
    collection = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "tool": tool,
            "slide_id": slide_id,
            "count": len(features),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, indent=2))
    return str(path)


def load_geojson(path: str) -> List[Dict]:
    """Load features from a GeoJSON file."""
    data = json.loads(Path(path).read_text())
    return data.get("features", [])
