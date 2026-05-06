#!/usr/bin/env python3
"""Mitosis detection pipeline — YOLO-based mitotic cell detection in histopathology patches."""

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tiatoolbox.tools import stainnorm
from ultralytics import YOLO

logger = logging.getLogger("mitosis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

# --- Constants ---
SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / "mitosis_yolo_v8.pt"
DEFAULT_TARGET_IMAGE = SCRIPT_DIR / "target_image.png"
PATCH_SIZE = 256
MITOSIS_CLASS = 1
BBOX_COLOR = (0, 255, 0)
BBOX_WIDTH = 3
TUMOR_SUBDIR = "tumor/images"
MITOSIS_SUBDIR = "mitosis"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}


def _parse_coords(filename: str) -> Tuple[int, int]:
    """Extract (x, y) from patch filename like 'patient_1024_2048.png'."""
    nums = list(map(int, re.findall(r"(\d+)", filename)))
    return (nums[-2], nums[-1]) if len(nums) >= 2 else (0, 0)


def _build_geojson_feature(x1, y1, x2, y2, detection_id, image_name=""):
    """Build a single GeoJSON polygon feature from a bounding box."""
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]],
        },
        "properties": {
            "detection_id": detection_id,
            "class": "mitosis",
            "image_name": image_name,
        },
    }


def _find_patients(folder: Path) -> List[Path]:
    """Find patient dirs that contain tumor/images/."""
    return sorted(
        d for d in folder.iterdir()
        if d.is_dir() and (d / TUMOR_SUBDIR).is_dir()
    )


def _find_images(directory: Path) -> List[Path]:
    """Find image files in a directory."""
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


class MitosisDetector:
    """YOLO-based mitosis detector with optional stain normalization."""

    def __init__(self, model_path: str, target_image_path: str = None, patch_size: int = PATCH_SIZE):
        self.model_path = Path(model_path)
        self.patch_size = patch_size
        self.model = None
        self.stain_normalizer = None

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        target = Path(target_image_path) if target_image_path else DEFAULT_TARGET_IMAGE
        if target.exists():
            self._init_stain_normalizer(target)

    def _init_stain_normalizer(self, target_path: Path):
        """Initialize Macenko stain normalizer."""
        try:
            target = cv2.imread(str(target_path))
            if target is not None:
                self.stain_normalizer = stainnorm.get_normalizer("Macenko")
                self.stain_normalizer.fit(target)
                logger.info("Stain normalizer initialized")
        except Exception as e:
            logger.warning("Stain normalizer setup failed: %s", e)

    def _load_model(self):
        if self.model is None:
            logger.info("Loading YOLO model from %s", self.model_path)
            self.model = YOLO(str(self.model_path))

    def _normalize(self, patch: Image.Image) -> Image.Image:
        """Apply stain normalization. Returns original on failure."""
        if self.stain_normalizer is None:
            return patch
        try:
            bgr = cv2.cvtColor(np.array(patch), cv2.COLOR_RGB2BGR)
            normalized = self.stain_normalizer.transform(bgr)
            return Image.fromarray(cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB))
        except Exception:
            return patch

    def _detect(self, image: Image.Image) -> List[Tuple[float, float, float, float]]:
        """Run YOLO inference on a single image. Returns list of (x1, y1, x2, y2)."""
        normalized = self._normalize(image)
        results = self.model(normalized, verbose=False)
        detections = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            for i, bbox in enumerate(result.boxes.xyxy):
                if result.boxes.cls[i] == MITOSIS_CLASS:
                    detections.append(tuple(bbox.detach().cpu().tolist()))
        return detections

    # --- Single image mode ---

    def detect_single(self, image_path: str, output_dir: str):
        """Detect mitosis in a single large image by splitting into patches."""
        self._load_model()
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        original = Image.open(image_path)
        w, h = original.size
        all_detections = []

        for y in range(0, h, self.patch_size):
            for x in range(0, w, self.patch_size):
                patch = original.crop((x, y, min(x + self.patch_size, w), min(y + self.patch_size, h)))
                for dx1, dy1, dx2, dy2 in self._detect(patch):
                    all_detections.append((dx1 + x, dy1 + y, dx2 + x, dy2 + y))

        logger.info("Detected %d mitosis in %s", len(all_detections), image_path.name)

        base = image_path.stem
        self._save_detections(all_detections, output_dir, base)
        self._save_visualization(original, all_detections, output_dir / f"{base}_annotated.png")

        return all_detections

    # --- Batch mode ---

    def detect_batch(self, patients_folder: str, output_dir: str):
        """Process all patients' tumor patches in batch mode."""
        self._load_model()
        patients_path = Path(patients_folder)
        patient_dirs = _find_patients(patients_path)

        if not patient_dirs:
            logger.error("No patient directories with %s found", TUMOR_SUBDIR)
            return

        all_stats = []
        for i, patient_dir in enumerate(patient_dirs, 1):
            logger.info("Patient %d/%d: %s", i, len(patient_dirs), patient_dir.name)
            try:
                stats = self._process_patient(patient_dir)
                all_stats.append(stats)
            except Exception as e:
                logger.error("Failed %s: %s", patient_dir.name, e)

        if all_stats:
            df = pd.DataFrame(all_stats)
            summary_path = Path(output_dir) / "mitosis_analysis_summary.csv"
            df.to_csv(summary_path, index=False)
            logger.info("Saved summary to %s (%d patients)", summary_path, len(all_stats))

    def _process_patient(self, patient_dir: Path) -> Dict:
        """Process all tumor patches for one patient."""
        name = patient_dir.name
        mitosis_dir = patient_dir / MITOSIS_SUBDIR
        mitosis_dir.mkdir(parents=True, exist_ok=True)

        images = _find_images(patient_dir / TUMOR_SUBDIR)
        if not images:
            logger.warning("No images for %s", name)
            return self._empty_stats(name)

        all_detections = []
        rows = []
        geojson_features = []

        for image_path in images:
            patch_x, patch_y = _parse_coords(image_path.name)
            try:
                detections = self._detect(Image.open(image_path))
            except Exception as e:
                logger.warning("Error on %s: %s", image_path.name, e)
                continue

            if not detections:
                continue

            for idx, (lx1, ly1, lx2, ly2) in enumerate(detections):
                gx1, gy1 = lx1 + patch_x, ly1 + patch_y
                gx2, gy2 = lx2 + patch_x, ly2 + patch_y
                rows.append({
                    "patient_id": name,
                    "image_name": image_path.name,
                    "x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2,
                })
                geojson_features.append(_build_geojson_feature(
                    gx1, gy1, gx2, gy2,
                    f"{name}_{image_path.stem}_det_{idx}",
                    image_path.name,
                ))

            all_detections.extend(detections)

        # Save results
        if rows:
            pd.DataFrame(rows).to_csv(mitosis_dir / f"{name}_mitosis_detections.csv", index=False)
            with open(mitosis_dir / f"{name}_mitosis_detections.geojson", "w") as f:
                json.dump({"type": "FeatureCollection", "features": geojson_features}, f, indent=2)

        total = len(all_detections)
        images_with = len({r["image_name"] for r in rows})
        stats = {
            "patient_id": name,
            "total_images": len(images),
            "total_mitosis": total,
            "mitosis_density": total / len(images),
            "images_with_mitosis": images_with,
            "avg_mitosis_per_positive_image": total / images_with if images_with else 0.0,
        }

        with open(mitosis_dir / f"{name}_mitosis_summary.json", "w") as f:
            json.dump(stats, f, indent=2)

        logger.info("%s: %d mitosis in %d images", name, total, len(images))
        return stats

    @staticmethod
    def _empty_stats(name: str) -> Dict:
        return {
            "patient_id": name, "total_images": 0, "total_mitosis": 0,
            "mitosis_density": 0.0, "images_with_mitosis": 0,
            "avg_mitosis_per_positive_image": 0.0,
        }

    # --- Output helpers ---

    def _save_detections(self, detections, output_dir: Path, base_name: str):
        """Save detections as JSON + GeoJSON."""
        # JSON
        with open(output_dir / f"{base_name}_detections.json", "w") as f:
            json.dump({
                "detections": [{"x1": x1, "y1": y1, "x2": x2, "y2": y2} for x1, y1, x2, y2 in detections],
                "count": len(detections),
            }, f, indent=2)

        # GeoJSON
        features = [
            _build_geojson_feature(x1, y1, x2, y2, f"{base_name}_det_{i}")
            for i, (x1, y1, x2, y2) in enumerate(detections)
        ]
        with open(output_dir / f"{base_name}_detections.geojson", "w") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f, indent=2)

    @staticmethod
    def _save_visualization(image: Image.Image, detections, path: Path):
        draw = ImageDraw.Draw(image)
        for x1, y1, x2, y2 in detections:
            draw.rectangle([(x1, y1), (x2, y2)], outline=BBOX_COLOR, width=BBOX_WIDTH)
        image.save(path)


def main():
    parser = argparse.ArgumentParser(description="Mitosis detection in histopathology images")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-i", "--input", help="Single image path")
    group.add_argument("--patients_folder_path", help="Patients folder for batch mode")
    parser.add_argument("-m", "--model", default=str(DEFAULT_MODEL_PATH), help="YOLO model path")
    parser.add_argument("-t", "--target-image", default=str(DEFAULT_TARGET_IMAGE), help="Stain normalization target")
    parser.add_argument("-o", "--output-dir", default="./masks", help="Output directory")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    detector = MitosisDetector(args.model, args.target_image, args.patch_size)

    if args.input:
        detector.detect_single(args.input, args.output_dir)
    else:
        output = args.output_dir if args.output_dir != "./masks" else args.patients_folder_path
        detector.detect_batch(args.patients_folder_path, output)


if __name__ == "__main__":
    main()
