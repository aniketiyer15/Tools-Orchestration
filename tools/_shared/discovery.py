"""Patient and image discovery utilities."""

from pathlib import Path
import re
from typing import List, Tuple

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".svs", ".ndpi"}


def discover_patients(folder: Path, require_subdir: str = None) -> List[Path]:
    """Find patient directories, optionally requiring a specific subdirectory.

    Args:
        folder: Base directory containing patient subdirectories.
        require_subdir: If set, only return patients that have this subdir
                        (e.g. "tumor/images").

    Returns:
        Sorted list of patient directory Paths.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []

    patients = []
    for item in sorted(folder.iterdir()):
        if not item.is_dir() or item.name.startswith("."):
            continue
        if require_subdir:
            if (item / require_subdir).is_dir():
                patients.append(item)
        else:
            patients.append(item)
    return patients


def find_images(
    directory: Path,
    extensions: set = None,
    recursive: bool = False,
    skip_dirs: set = None,
) -> List[Path]:
    """Find image files in a directory.

    Args:
        directory: Directory to search.
        extensions: Set of allowed extensions (default: common image formats).
        recursive: Whether to search subdirectories.
        skip_dirs: Directory names to skip (e.g. {"stroma_masks", "tumor_masks"}).

    Returns:
        Sorted list of image file Paths.
    """
    extensions = extensions or IMAGE_EXTENSIONS
    skip_dirs = skip_dirs or set()
    directory = Path(directory)

    if not directory.is_dir():
        return []

    if recursive:
        results = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in extensions:
                if not any(sd in path.parts for sd in skip_dirs):
                    results.append(path)
        return results
    else:
        return sorted(
            p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions
        )


def parse_patch_coords(filename: str) -> Tuple[int, int]:
    """Extract (x, y) coordinates from a patch filename.

    Patch filenames follow: {patient}_{x}_{y}.png
    Returns (0, 0) if parsing fails.
    """
    try:
        coords = list(map(int, re.findall(r"(\d+)", filename)))
        if len(coords) >= 2:
            return coords[-2], coords[-1]
    except (ValueError, IndexError):
        pass
    return 0, 0
