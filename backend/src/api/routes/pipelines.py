"""Pipeline management API."""

from fastapi import APIRouter

router = APIRouter(prefix="/api/pipelines", tags=["pipelines"])


@router.get("")
async def list_pipelines():
    """List available pipeline templates."""
    return {
        "pipelines": [
            {
                "name": "handcrafted",
                "description": "Traditional feature extraction pipeline",
                "tools": [
                    "patch_extraction",
                    "tumor_detection",
                    "mitosis",
                    "tubules",
                    "nuclei",
                    "collagen",
                    "combine_features",
                    "survival_analysis",
                ],
            },
            {
                "name": "foundation",
                "description": "Foundation model feature extraction",
                "tools": ["trident", "mil", "combine_features", "survival_analysis"],
            },
            {
                "name": "spatial",
                "description": "Spatial TIL analysis",
                "tools": ["patch_extraction", "spatil", "combine_features", "survival_analysis"],
            },
        ]
    }
