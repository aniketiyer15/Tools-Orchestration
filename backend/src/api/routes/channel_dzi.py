"""Per-channel deep-zoom tile serving for multi-channel OME-TIFFs.

Reads MIPHEI-ViT predictions and similar pyramidal OME-TIFFs where each
channel is a separate TIFF page, with subIFDs holding the pyramid for
that page. Channel names come from OME-XML in the image-description.

Serves one channel as a colorized RGBA DZI pyramid that overlays cleanly
on top of the base H&E.

Used by /api/viewer/channel_dzi/* endpoints.
"""
from __future__ import annotations

import io
import logging
import math
import threading
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger("viewer.channel_dzi")

# DZI conventions — match the H&E tile size for visual coherence.
TILE_SIZE = 254
OVERLAP = 1


# Per-marker false-color (RGB 0..255). Order matches MIPHEI-ViT's 16 channels.
# These follow the standard mIF visualization conventions: nuclear blue,
# T-cells red, macrophages orange, etc. Falls back to white for unknown markers.
CHANNEL_COLORS: dict[str, tuple[int, int, int]] = {
    "Hoechst":    (0,   100, 255),
    "CD31":       (255, 0,   255),
    "CD45":       (0,   255, 100),
    "CD68":       (255, 140, 0),
    "CD4":        (0,   255, 255),
    "FOXP3":      (255, 255, 0),
    "CD8a":       (255, 0,   0),
    "CD45RO":     (255, 100, 200),
    "CD20":       (180, 255, 0),
    "PD-L1":      (200, 0,   255),
    "CD3e":       (255, 120, 80),
    "CD163":      (100, 100, 255),
    "E-cadherin": (255, 255, 255),
    "Ki67":       (255, 215, 0),
    "Pan-CK":     (0,   200, 200),
    "SMA":        (255, 160, 150),
}
DEFAULT_COLOR = (255, 255, 255)


# Memory tile cache. Keyed by (ome_path, channel_idx, level, col, row).
# Bounded so a few large slides don't OOM the backend. PNG RGBA tiles run
# ~30-80KB each, so 8000 tiles ≈ 250-650MB.
# Lock guards both the dict mutations and the hit/miss counters because
# FastAPI runs sync handlers on a thread pool, so concurrent get_tile calls
# would race on `len(...) >= MAX` then `pop(next(iter(...)))`.
_tile_cache: dict[tuple, bytes] = {}
_TILE_CACHE_MAX = 8000
_cache_lock = threading.Lock()
_cache_hits = 0
_cache_misses = 0


@lru_cache(maxsize=16)
def _open_ome(path: str) -> dict:
    """Open OME-TIFF and extract channel layout. Returns metadata dict.

    Each channel is a separate TIFF page; subIFDs hold the pyramid levels
    for that page. (MIPHEI-ViT writes with `subifd=True, pyramid=True`.)
    """
    import pyvips

    img = pyvips.Image.new_from_file(path, access="random", page=0)
    full_w = img.width
    full_h = img.height
    n_channels = int(img.get("n-pages")) if "n-pages" in img.get_fields() else 1
    n_subifds = int(img.get("n-subifds")) if "n-subifds" in img.get_fields() else 0

    # DZI levels go from 1×1 up to full res. Matches OpenSlide DeepZoomGenerator.
    max_dim = max(full_w, full_h)
    dzi_levels = int(math.ceil(math.log2(max_dim))) + 1

    # Extract channel names from OME-XML in the image-description, if present.
    channel_names: list[str] = []
    try:
        ome_xml = img.get("image-description") or ""
        import re
        for m in re.finditer(r'<Channel[^>]*Name="([^"]+)"', ome_xml):
            channel_names.append(m.group(1))
    except Exception:
        channel_names = []
    if len(channel_names) != n_channels:
        channel_names = [f"Channel {i}" for i in range(n_channels)]

    return {
        "path": path,
        "n_channels": n_channels,
        "channel_names": channel_names,
        "full_w": full_w,
        "full_h": full_h,
        "dzi_levels": dzi_levels,
        "n_subifds": n_subifds,
    }


@lru_cache(maxsize=64)
def _channel_intensity_range(path: str, channel_idx: int) -> tuple[float, float]:
    """Compute per-channel display range (1st / 99th percentile) at a low pyramid level.

    Used to map raw intensities to display alpha. Cached per channel — each
    OME-TIFF has fixed prediction stats so this only runs once per channel.
    """
    import pyvips

    # Read the smallest available pyramid level for stats — fast and
    # representative enough. n_pyramid = full-res + n_subifds.
    n_pyramid = _ome_pyramid_count(path)
    stats_level = n_pyramid - 1
    img = _read_channel_at_level(path, channel_idx, stats_level)
    arr = img  # pyvips Image
    try:
        # vips_percent: threshold below which N% of pixels fall.
        # Use 1st/99th to be robust to outliers and dead pixels.
        lo = float(arr.percent(1))
        hi = float(arr.percent(99))
        # Sparse channels can have lo == hi == 0 (mostly background).
        # Fall back to image max so the few signal pixels are visible.
        if hi - lo < 1e-6:
            hi = float(arr.max())
        if hi - lo < 1e-6:
            lo, hi = 0.0, 1.0
        return lo, hi
    except Exception as e:
        logger.warning("Intensity-range fallback for ch=%d: %s", channel_idx, e)
        return 0.0, 1.0


def _read_channel_at_level(path: str, channel_idx: int, level: int):
    """Return a pyvips Image of the requested channel at a pyramid level.

    `level` is the OME-TIFF pyramid level: 0 = full resolution, 1 = half, etc.
    Caller is responsible for clamping `level` to what the file actually has.
    """
    import pyvips

    meta = _open_ome(path)
    if not (0 <= channel_idx < meta["n_channels"]):
        raise ValueError(f"channel_idx {channel_idx} out of range")

    # Each channel is a TIFF page; subIFDs are the pyramid for that page.
    # subifd=-1 (the default) means "full-res page IFD", subifd=0 is the
    # first downsampled level, etc.
    if level == 0:
        return pyvips.Image.new_from_file(path, access="random", page=channel_idx)
    return pyvips.Image.new_from_file(
        path, access="random", page=channel_idx, subifd=level - 1
    )


def _intensity_to_rgba_tile(channel_img, color: tuple[int, int, int],
                             vmin: float, vmax: float) -> bytes:
    """Map a single-band intensity image to a colorized RGBA PNG.

    - Linear normalize to [0, 1] using (vmin, vmax) clipping.
    - Output channels: R = color.r * norm, G = color.g * norm, B = color.b * norm.
    - Alpha = norm * 255 — low-signal pixels become transparent so the H&E shows.
    """
    import pyvips

    img = channel_img
    if vmax - vmin < 1e-6:
        vmax = vmin + 1.0
    # Normalize to 0..1 in float, clipping at percentile range.
    # pyvips: x.max() / .min() return scalars; for elementwise clamp use
    # ((x < lo) * lo + (x >= lo) * x), but ifthenelse is the readable form.
    scaled = (img.cast("float") - vmin) / (vmax - vmin)
    norm = (scaled < 0).ifthenelse(0, (scaled > 1).ifthenelse(1, scaled))

    r = norm * color[0]
    g = norm * color[1]
    b = norm * color[2]
    a = norm * 255

    # Mark as sRGB so PNG encoder writes 4-band RGBA, not 2-band LA.
    # (libvips falls back to grayscale+alpha for "b-w" interpretation.)
    rgba = r.bandjoin([g, b, a]).cast("uchar").copy(interpretation="srgb")
    return rgba.write_to_buffer(".png")


def get_metadata(path: str) -> dict:
    """Return channel layout + names + display info for an OME-TIFF."""
    meta = _open_ome(path)
    channels = []
    for i, name in enumerate(meta["channel_names"]):
        rgb = CHANNEL_COLORS.get(name, DEFAULT_COLOR)
        channels.append({
            "index": i,
            "name": name,
            "color_rgb": list(rgb),
            "color_hex": "#{:02x}{:02x}{:02x}".format(*rgb),
        })
    return {
        "n_channels": meta["n_channels"],
        "width": meta["full_w"],
        "height": meta["full_h"],
        "dzi_levels": meta["dzi_levels"],
        "tile_size": TILE_SIZE,
        "channels": channels,
    }


def get_dzi_descriptor(path: str, channel_idx: int) -> str:
    """Return the DZI XML descriptor for one channel."""
    meta = _open_ome(path)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="png" Overlap="{OVERLAP}" TileSize="{TILE_SIZE}">'
        f'<Size Width="{meta["full_w"]}" Height="{meta["full_h"]}"/>'
        '</Image>'
    )


def get_tile(path: str, channel_idx: int, level: int, col: int, row: int) -> bytes:
    """Return a colorized RGBA PNG tile. Cached on success."""
    global _cache_hits, _cache_misses

    key = (path, channel_idx, level, col, row)
    with _cache_lock:
        cached = _tile_cache.get(key)
        if cached is not None:
            _cache_hits += 1
            return cached
        _cache_misses += 1

    meta = _open_ome(path)
    if not (0 <= level < meta["dzi_levels"]):
        raise ValueError(f"level {level} out of range [0, {meta['dzi_levels']})")

    # DZI levels go from 0 (1×1) up to dzi_levels-1 (full res). Map to OME-TIFF
    # pyramid levels (0 = full res, 1 = half, ...). This is the inversion.
    ome_level = meta["dzi_levels"] - 1 - level
    # Clamp to what the OME-TIFF actually has — past a point we just downsize
    # the smallest available level.
    n_pyramid = _ome_pyramid_count(path)
    actual_ome_level = min(ome_level, n_pyramid - 1)

    # Target dims for this DZI level (image dims after the conceptual shrink).
    level_w = max(1, meta["full_w"] >> ome_level)
    level_h = max(1, meta["full_h"] >> ome_level)

    channel_img = _read_channel_at_level(path, channel_idx, actual_ome_level)

    # If we had to clamp (DZI wants a smaller level than OME has) the shrink
    # factor can be huge (e.g. 512×) at very small DZI levels. `shrink()`
    # truncates to integer dims and produces a 0-band image when the source
    # is small. Use resize with explicit target dims instead — robust to
    # any factor and guarantees output is at least 1×1.
    if actual_ome_level < ome_level:
        scale_x = level_w / channel_img.width
        scale_y = level_h / channel_img.height
        channel_img = channel_img.resize(scale_x, vscale=scale_y)
        # resize can be off-by-one due to rounding; recompute level dims.
        level_w = channel_img.width
        level_h = channel_img.height

    # Validate (col, row) against actual tile grid.
    cols = max(1, math.ceil(level_w / TILE_SIZE))
    rows = max(1, math.ceil(level_h / TILE_SIZE))
    if not (0 <= col < cols and 0 <= row < rows):
        raise ValueError(
            f"tile ({col},{row}) out of grid {cols}x{rows} at level={level}"
        )

    # Compute the tile region in image coords at the DZI level.
    x = col * TILE_SIZE - (OVERLAP if col > 0 else 0)
    y = row * TILE_SIZE - (OVERLAP if row > 0 else 0)
    w = min(TILE_SIZE + (OVERLAP if col > 0 else 0) + OVERLAP, level_w - x)
    h = min(TILE_SIZE + (OVERLAP if row > 0 else 0) + OVERLAP, level_h - y)
    if w <= 0 or h <= 0:
        raise ValueError(f"tile out of bounds at level={level} col={col} row={row}")

    region = channel_img.crop(x, y, w, h)

    name = meta["channel_names"][channel_idx]
    color = CHANNEL_COLORS.get(name, DEFAULT_COLOR)
    vmin, vmax = _channel_intensity_range(path, channel_idx)

    png = _intensity_to_rgba_tile(region, color, vmin, vmax)

    with _cache_lock:
        if len(_tile_cache) >= _TILE_CACHE_MAX:
            # FIFO eviction (insertion-ordered dict).
            try:
                _tile_cache.pop(next(iter(_tile_cache)))
            except StopIteration:
                pass
        _tile_cache[key] = png
    return png


@lru_cache(maxsize=16)
def _ome_pyramid_count(path: str) -> int:
    """Total pyramid levels available: full-res page + each subIFD."""
    meta = _open_ome(path)
    # Level 0 (full-res page IFD) plus n_subifds further downsampled levels.
    return 1 + meta.get("n_subifds", 0)


def cache_stats() -> dict:
    with _cache_lock:
        return {
            "size": len(_tile_cache),
            "max": _TILE_CACHE_MAX,
            "hits": _cache_hits,
            "misses": _cache_misses,
        }
