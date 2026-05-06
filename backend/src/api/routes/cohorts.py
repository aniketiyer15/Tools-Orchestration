"""Cohort browsing API."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Request

from backend.src.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/cohorts", tags=["cohorts"])


def _parse_cohort_dirs() -> dict[str, Path]:
    """Parse COHORT_DIRECTORIES env var into {name: path} dict."""
    cohorts: dict[str, Path] = {}
    if not settings.cohort_directories:
        return cohorts
    for entry in settings.cohort_directories.split(","):
        entry = entry.strip()
        if ":" in entry:
            name, path_str = entry.split(":", 1)
            cohorts[name.strip()] = Path(path_str.strip())
    return cohorts


@router.get("")
async def list_cohorts():
    """List available cohorts."""
    cohorts = _parse_cohort_dirs()
    return {
        "cohorts": [
            {"id": name, "path": str(path), "exists": path.is_dir()}
            for name, path in cohorts.items()
        ]
    }


@router.get("/{cohort_id}/wsis")
async def list_wsis(cohort_id: str):
    """List WSI files in a cohort."""
    cohorts = _parse_cohort_dirs()
    if cohort_id not in cohorts:
        return {"error": f"Cohort {cohort_id} not found"}, 404

    cohort_path = cohorts[cohort_id]
    if not cohort_path.is_dir():
        return {"wsis": []}

    wsi_extensions = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".vms", ".scn"}
    wsis = []
    for f in cohort_path.rglob("*"):
        if f.suffix.lower() in wsi_extensions:
            wsis.append(
                {
                    "name": f.name,
                    "path": str(f.relative_to(cohort_path)),
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                }
            )

    return {"cohort_id": cohort_id, "wsis": wsis, "total": len(wsis)}
