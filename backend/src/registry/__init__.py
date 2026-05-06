"""Tool registry — discovers, validates, and serves tool definitions."""

from __future__ import annotations

import logging
from pathlib import Path

from .discovery import discover_tools
from .loader import SkillLoader
from .schema import ToolManifest
from .validation import validate_dag

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Singleton registry that discovers tools and provides layered access."""

    def __init__(self, tools_dir: Path):
        self._tools = discover_tools(tools_dir)
        self._warnings = validate_dag(self._tools)
        self.loader = SkillLoader(self._tools)
        logger.info(
            "Registry initialized: %d tools, %d warnings",
            len(self._tools),
            len(self._warnings),
        )

    @property
    def tools(self) -> dict[str, ToolManifest]:
        return self._tools

    @property
    def warnings(self) -> list[str]:
        return self._warnings

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> ToolManifest:
        return self._tools[name]
