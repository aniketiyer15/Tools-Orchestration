"""Shared utilities for all tools — avoids code duplication."""

from .io import load_image, save_mask, save_features_csv
from .discovery import discover_patients, find_images, parse_patch_coords
from .geojson import create_bbox_feature, create_polygon_feature, create_feature_collection
from .log import setup_logger
from .device import get_device, gpu_id
from .output import (
    make_patch_feature,
    make_detection_feature,
    save_geojson,
    load_geojson,
    value_to_color,
)
from .wsi_reader import iter_patches, get_patch_coords
