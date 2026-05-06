#!/usr/bin/env python3
"""Wrap the existing MediVLM HE pipeline as a Tool-Orchestration tool."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent


PATCH_SIZE = 896
TARGET_LEVEL = 2
MAX_CENTER_PATCHES = 75
MAX_EDGE_PATCHES = 50
TISSUE_THRESHOLD = 0.7
EDGE_THRESHOLD = 0.02


def _short_id(slide_id: str) -> str:
    match = re.search(r"-(\d+)", slide_id)
    return match.group(1) if match else slide_id


def _run_tiling(ndpi_path: Path, output_dir: Path) -> None:
    import cv2
    import numpy as np
    import openslide

    output_dir.mkdir(parents=True, exist_ok=True)
    slide_id = ndpi_path.stem

    slide = openslide.OpenSlide(str(ndpi_path))
    width, height = slide.level_dimensions[TARGET_LEVEL]
    downsample = slide.level_downsamples[TARGET_LEVEL]

    thumbnail = slide.get_thumbnail((width // 16, height // 16))
    thumb_rgb = np.array(thumbnail.convert("RGB"))
    hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)

    lower_tissue = np.array([0, 15, 40])
    upper_tissue = np.array([180, 255, 235])

    tissue_mask = cv2.inRange(hsv, lower_tissue, upper_tissue)
    kernel = np.ones((5, 5), np.uint8)
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, kernel)
    edge_mask = cv2.dilate(tissue_mask, kernel, iterations=2) - cv2.erode(tissue_mask, kernel, iterations=2)
    tissue_mask_bool = tissue_mask > 0

    center_coords: list[tuple[int, int, str]] = []
    edge_coords: list[tuple[int, int, str]] = []

    scale_y = tissue_mask.shape[0] / height
    scale_x = tissue_mask.shape[1] / width

    for y in range(0, height - PATCH_SIZE + 1, PATCH_SIZE):
        for x in range(0, width - PATCH_SIZE + 1, PATCH_SIZE):
            my1, my2 = int(y * scale_y), int((y + PATCH_SIZE) * scale_y)
            mx1, mx2 = int(x * scale_x), int((x + PATCH_SIZE) * scale_x)
            patch_mask = tissue_mask_bool[my1:my2, mx1:mx2]
            patch_edge = edge_mask[my1:my2, mx1:mx2]
            if patch_mask.size == 0:
                continue

            density = float(np.mean(patch_mask))
            edge_density = float(np.mean(patch_edge > 0))
            if density >= TISSUE_THRESHOLD:
                if edge_density > EDGE_THRESHOLD:
                    edge_coords.append((x, y, "edge"))
                else:
                    center_coords.append((x, y, "center"))

    random.shuffle(center_coords)
    random.shuffle(edge_coords)
    final_coords = center_coords[:MAX_CENTER_PATCHES] + edge_coords[:MAX_EDGE_PATCHES]

    slide_lock = threading.Lock()

    def save_tile(item: tuple[int, tuple[int, int, str]]) -> dict[str, int | float | str]:
        idx, (x, y, patch_type) = item
        patch_name = f"{patch_type}_{idx:03d}_lv2.png"
        patch_path = output_dir / patch_name
        with slide_lock:
            patch_img = slide.read_region(
                (int(x * downsample), int(y * downsample)),
                TARGET_LEVEL,
                (PATCH_SIZE, PATCH_SIZE),
            ).convert("RGB")
        patch_img.save(patch_path)
        x0_level0 = int(x * downsample)
        y0_level0 = int(y * downsample)
        return {
            "patch_name": patch_name,
            "patch_type": patch_type,
            "x_level2": x,
            "y_level2": y,
            "x_level0": x0_level0,
            "y_level0": y0_level0,
            "patch_size_level0": int(PATCH_SIZE * downsample),
            "level": TARGET_LEVEL,
            "patch_size": PATCH_SIZE,
            "downsample": downsample,
        }

    with ThreadPoolExecutor(max_workers=4) as executor:
        manifest = list(executor.map(save_tile, enumerate(final_coords)))

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "slide_id": slide_id,
                "source_file": str(ndpi_path),
                "num_patches": len(manifest),
                "patches": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    slide.close()
    print(f"Saved {len(manifest)} HE patches to {output_dir}")
    print(f"Saved manifest to {manifest_path}")


def _resolve_slide_dir(slide_dir: Path) -> Path:
    if not slide_dir.is_dir():
        raise FileNotFoundError(f"Slide directory not found: {slide_dir}")

    nested_slide_dir = slide_dir / "slide_dir"
    if not (slide_dir / "manifest.json").exists() and nested_slide_dir.is_dir():
        if (nested_slide_dir / "manifest.json").exists():
            return nested_slide_dir
    return slide_dir


def run_pipeline(output_dir: Path, ndpi_path: Path | None = None, slide_dir: Path | None = None) -> None:
    from localization import build_geojson, load_patch_registry, parse_batch_attributions
    from patch_inference import PatchBatchInferencer
    from slide_summary import SlideSummarizer

    output_dir.mkdir(parents=True, exist_ok=True)

    if slide_dir is None:
        if ndpi_path is None:
            raise ValueError("Either ndpi_path or slide_dir must be provided.")
        if not ndpi_path.is_file():
            raise FileNotFoundError(f"NDPI file not found: {ndpi_path}")
        tiled_output_dir = output_dir / "slide_dir"
        print(f"Tiling NDPI first: {ndpi_path}")
        _run_tiling(ndpi_path, tiled_output_dir)
        slide_dir = tiled_output_dir

    slide_dir = _resolve_slide_dir(slide_dir)

    slide_id = slide_dir.name
    short_id = _short_id(slide_id)

    patch_json = output_dir / "patch_level_outputs.json"
    report_txt = output_dir / f"{short_id}_slide_report_batches.txt"
    geojson_path = output_dir / f"{short_id}_findings.geojson"

    print(f"Processing HE slide: {slide_id}")
    print(f"Input directory: {slide_dir}")
    print(f"Output directory: {output_dir}")

    inferencer = PatchBatchInferencer()
    summarizer = SlideSummarizer(model=inferencer.model, processor=inferencer.processor)

    batch_outputs = inferencer.run_slide(str(slide_dir))
    if not batch_outputs:
        raise RuntimeError(f"No patch batches were produced for slide: {slide_id}")

    patch_json.write_text(
        json.dumps(batch_outputs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved patch-level outputs to {patch_json}")

    final_report = summarizer.summarize(slide_id, batch_outputs)
    report_txt.write_text(final_report, encoding="utf-8")
    print(f"Saved slide report to {report_txt}")

    patch_registry = load_patch_registry(str(slide_dir))
    attributions = parse_batch_attributions(batch_outputs)
    geojson = build_geojson(attributions, patch_registry)
    geojson_path.write_text(
        json.dumps(geojson, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved localization GeoJSON to {geojson_path}")

    manifest_path = slide_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            source_file = manifest.get("source_file")
            if source_file:
                source_path = Path(source_file)
                export_dir = source_path.parent
                export_name = f"{source_path.stem}_medivlm_he_findings.geojson"
                export_path = export_dir / export_name
                if export_dir.exists():
                    shutil.copyfile(geojson_path, export_path)
                    print(f"Copied viewer overlay GeoJSON to {export_path}")
        except Exception as exc:
            print(f"[WARN] Unable to export GeoJSON near source slide: {exc}")

    print(final_report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MediVLM HE slide analysis pipeline.")
    parser.add_argument(
        "--ndpi_path",
        type=Path,
        required=False,
        help="Path to a raw NDPI whole-slide image.",
    )
    parser.add_argument(
        "--slide_dir",
        type=Path,
        required=False,
        help="Path to a pre-tiled slide directory containing patch PNGs and manifest.json.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory where outputs will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.output_dir, ndpi_path=args.ndpi_path, slide_dir=args.slide_dir)


if __name__ == "__main__":
    main()
