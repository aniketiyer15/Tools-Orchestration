"""WSI deep-zoom tile serving via OpenSlide — with tile caching."""

from __future__ import annotations

import glob as _glob
import io
import logging
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from backend.src.config import settings
from backend.src.api.routes import channel_dzi as ch_dzi

logger = logging.getLogger("viewer")
router = APIRouter(prefix="/api/viewer", tags=["viewer"])

TILE_SIZE = 254
OVERLAP = 1
FORMAT = "jpeg"
TILE_QUALITY = 85

# Tile cache: keyed by (path, level, col, row). Bounded to ~500MB at ~50KB/tile avg.
# At 50KB avg JPEG tile, 10000 tiles ≈ 500MB RAM.
_tile_cache: dict[tuple, bytes] = {}
_tile_cache_max = 10_000
_tile_cache_hits = 0
_tile_cache_misses = 0


def _parse_cohort_dirs() -> dict[str, Path]:
    cohorts: dict[str, Path] = {}
    if not settings.cohort_directories:
        return cohorts
    for entry in settings.cohort_directories.split(","):
        entry = entry.strip()
        if ":" in entry:
            name, path_str = entry.split(":", 1)
            cohorts[name.strip()] = Path(path_str.strip())
    return cohorts


def _resolve_wsi_path(cohort_id: str, wsi_path: str) -> Path:
    cohorts = _parse_cohort_dirs()
    if cohort_id not in cohorts:
        raise HTTPException(404, f"Cohort '{cohort_id}' not found")
    root = cohorts[cohort_id].resolve()
    full = (cohorts[cohort_id] / wsi_path).resolve()
    # is_relative_to avoids the startswith edge case where a sibling dir
    # whose name begins with the root's name (e.g. /data/wsX vs /data/ws)
    # would slip past a substring check.
    if not full.is_relative_to(root):
        raise HTTPException(400, "Path traversal detected")
    if not full.exists():
        raise HTTPException(404, f"WSI not found: {wsi_path}")
    return full


@lru_cache(maxsize=16)
def _open_slide(path: str):
    import openslide

    logger.info("Opening slide: %s", path)
    return openslide.OpenSlide(path)


@lru_cache(maxsize=16)
def _get_dzi(path: str):
    from openslide import deepzoom

    return deepzoom.DeepZoomGenerator(_open_slide(path), tile_size=TILE_SIZE, overlap=OVERLAP)


def _get_tile_cached(path: str, level: int, col: int, row: int) -> bytes:
    global _tile_cache_hits, _tile_cache_misses

    key = (path, level, col, row)
    if key in _tile_cache:
        _tile_cache_hits += 1
        return _tile_cache[key]

    _tile_cache_misses += 1
    dzi = _get_dzi(path)
    tile = dzi.get_tile(level, (col, row))
    buf = io.BytesIO()
    tile.save(buf, "JPEG", quality=TILE_QUALITY)
    data = buf.getvalue()

    # Evict oldest entries if cache is full (simple FIFO)
    if len(_tile_cache) >= _tile_cache_max:
        oldest = next(iter(_tile_cache))
        del _tile_cache[oldest]

    _tile_cache[key] = data
    return data


@router.get("/health")
async def viewer_health():
    try:
        import openslide

        return {
            "status": "ok",
            "openslide_version": openslide.__version__,
            "tile_cache": {
                "size": len(_tile_cache),
                "max": _tile_cache_max,
                "hits": _tile_cache_hits,
                "misses": _tile_cache_misses,
                "hit_rate": f"{_tile_cache_hits / max(1, _tile_cache_hits + _tile_cache_misses):.1%}",
            },
        }
    except ImportError:
        return {"status": "unavailable"}


@router.get("/dzi/{cohort_id}/{wsi_path:path}.dzi")
async def get_dzi_descriptor(cohort_id: str, wsi_path: str):
    full_path = _resolve_wsi_path(cohort_id, wsi_path)
    dzi = _get_dzi(str(full_path))
    return Response(content=dzi.get_dzi(FORMAT), media_type="application/xml")


@router.get("/dzi/{cohort_id}/{wsi_path:path}_files/{level:int}/{col:int}_{row:int}.{fmt}")
async def get_tile(cohort_id: str, wsi_path: str, level: int, col: int, row: int, fmt: str):
    full_path = _resolve_wsi_path(cohort_id, wsi_path)
    dzi = _get_dzi(str(full_path))

    if level < 0 or level >= dzi.level_count:
        raise HTTPException(400, f"Invalid level: {level}")

    cols, rows = dzi.level_tiles[level]
    if col < 0 or col >= cols or row < 0 or row >= rows:
        raise HTTPException(400, f"Invalid tile: {col},{row}")

    data = _get_tile_cached(str(full_path), level, col, row)

    return Response(
        content=data,
        media_type=f"image/{fmt.lower()}",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/thumbnail/{cohort_id}/{wsi_path:path}")
async def get_thumbnail(cohort_id: str, wsi_path: str, size: int = 512):
    full_path = _resolve_wsi_path(cohort_id, wsi_path)
    slide = _open_slide(str(full_path))
    thumb = slide.get_thumbnail((size, size))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=85)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@router.get("/info/{cohort_id}/{wsi_path:path}")
async def get_slide_info(cohort_id: str, wsi_path: str):
    full_path = _resolve_wsi_path(cohort_id, wsi_path)
    slide = _open_slide(str(full_path))
    dzi = _get_dzi(str(full_path))
    return {
        "dimensions": slide.dimensions,
        "level_count": slide.level_count,
        "dzi_levels": dzi.level_count,
        "tile_size": TILE_SIZE,
        "properties": dict(list(slide.properties.items())[:20]),
    }


@router.get("/overlays/{cohort_id}/{wsi_path:path}")
async def get_overlays(cohort_id: str, wsi_path: str):
    """Discover overlay files for a slide.

    Two sources:
      - GeoJSON polygons next to the WSI (cohort dir tree).
      - Multi-channel OME-TIFFs in workspaces/*/output/*/ whose stem
        matches the slide stem (e.g. MIPHEI-ViT predictions). Served as
        per-channel raster DZI pyramids.
    """
    full_path = _resolve_wsi_path(cohort_id, wsi_path)
    slide_stem = full_path.stem
    overlays: list[dict] = []

    # GeoJSON polygons in the cohort dir tree.
    for geojson_path in full_path.parent.rglob("*.geojson"):
        overlays.append({
            "kind": "geojson",
            "name": geojson_path.stem,
            "path": str(geojson_path),
            "tool": _detect_tool_from_geojson(geojson_path),
            "url": f"/api/viewer/geojson/{cohort_id}/{geojson_path.relative_to(full_path.parent)}",
        })

    # Multi-channel OME-TIFFs in workspaces/*/output/*/.
    workspaces_root = Path(settings.workspaces_dir).resolve()
    if workspaces_root.exists():
        # glob.escape: slide_stem comes from a user-controlled WSI filename,
        # so escape any glob meta-chars (*, ?, [) before interpolating.
        safe_stem = _glob.escape(slide_stem)
        patterns = [f"*/output/*/{safe_stem}*.ome.tiff", f"*/output/*/{safe_stem}*.ome.tif"]
        seen: set[Path] = set()
        for pat in patterns:
            for ome in workspaces_root.glob(pat):
                if ome in seen:
                    continue
                seen.add(ome)
                try:
                    meta = ch_dzi.get_metadata(str(ome))
                except Exception as e:
                    logger.warning("Skipping unreadable OME-TIFF %s: %s", ome, e)
                    continue
                rel = ome.relative_to(workspaces_root)
                tool_name = ome.parent.name  # workspaces/{hash}/output/{tool}/...
                overlays.append({
                    "kind": "raster",
                    "name": f"{tool_name} ({meta['n_channels']} channels)",
                    "tool": tool_name,
                    "ome_path": str(rel),
                    "width": meta["width"],
                    "height": meta["height"],
                    "tile_size": meta["tile_size"],
                    "dzi_levels": meta["dzi_levels"],
                    "channels": meta["channels"],
                    "dzi_url_template": f"/api/viewer/channel_dzi/{rel}/{{channel}}.dzi",
                })

    return {"slide": wsi_path, "overlays": overlays}


@router.get("/geojson/{cohort_id}/{geojson_path:path}")
async def get_geojson(cohort_id: str, geojson_path: str):
    """Serve a GeoJSON overlay file (path-traversal safe)."""
    cohorts = _parse_cohort_dirs()
    if cohort_id not in cohorts:
        raise HTTPException(404, "Cohort not found")
    cohort_root = cohorts[cohort_id].resolve()
    full = (cohorts[cohort_id] / geojson_path).resolve()
    if not full.is_relative_to(cohort_root):
        raise HTTPException(400, "Path traversal detected")
    if not full.exists() or full.suffix != ".geojson":
        raise HTTPException(404, "GeoJSON not found")
    return Response(content=full.read_text(), media_type="application/json")


def _detect_tool_from_geojson(path):
    """Try to detect which tool produced a GeoJSON file."""
    import json

    try:
        data = json.loads(path.read_text())
        return data.get("properties", {}).get("tool", path.stem)
    except Exception:
        return path.stem


# ─── Channel DZI (multi-channel OME-TIFF overlays) ──────────────────────────
# Predictions from tools like MIPHEI-ViT live under workspaces_dir as
# pyramidal OME-TIFFs with channels stacked vertically. We serve each
# channel as its own colorized RGBA DZI pyramid that lays over the H&E.

def _resolve_ome_path(ome_path: str) -> Path:
    """Resolve an OME-TIFF path under workspaces_dir, with traversal protection."""
    workspaces_root = Path(settings.workspaces_dir).resolve()
    full = (workspaces_root / ome_path).resolve()
    if not full.is_relative_to(workspaces_root):
        raise HTTPException(400, "Path traversal detected")
    if not full.exists():
        raise HTTPException(404, f"OME-TIFF not found: {ome_path}")
    return full


@router.get("/channel_info/{ome_path:path}")
async def channel_info(ome_path: str):
    """Return channel layout, names, and per-channel display colors."""
    full = _resolve_ome_path(ome_path)
    try:
        return ch_dzi.get_metadata(str(full))
    except Exception as e:
        logger.exception("channel_info failed for %s", full)
        raise HTTPException(500, f"Failed to read OME-TIFF: {e}")


@router.get("/channel_dzi/{ome_path:path}/{channel_idx}.dzi")
async def channel_dzi_descriptor(ome_path: str, channel_idx: int):
    full = _resolve_ome_path(ome_path)
    try:
        xml = ch_dzi.get_dzi_descriptor(str(full), channel_idx)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(content=xml, media_type="application/xml")


@router.get("/channel_dzi/{ome_path:path}/{channel_idx}_files/{level:int}/{col:int}_{row:int}.png")
async def channel_dzi_tile(
    ome_path: str, channel_idx: int, level: int, col: int, row: int,
):
    full = _resolve_ome_path(ome_path)
    try:
        png = ch_dzi.get_tile(str(full), channel_idx, level, col, row)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("channel_dzi tile failed: %s [%d/%d_%d]", full, level, col, row)
        raise HTTPException(500, f"Tile render failed: {e}")
    return Response(
        content=png,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )
