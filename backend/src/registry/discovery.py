"""Auto-discover tools by scanning tools/*/SKILL.md at startup."""

from __future__ import annotations

import logging
from pathlib import Path

import frontmatter

from .schema import ToolManifest

logger = logging.getLogger(__name__)


def discover_tools(tools_dir: Path) -> dict[str, ToolManifest]:
    """Scan tools_dir for SKILL.md files, parse and validate each."""
    tools: dict[str, ToolManifest] = {}

    if not tools_dir.is_dir():
        logger.warning("Tools directory does not exist: %s", tools_dir)
        return tools

    for skill_path in sorted(tools_dir.glob("*/SKILL.md")):
        tool_dir = skill_path.parent
        tool_name = tool_dir.name

        if tool_name.startswith("_"):
            continue  # skip _template etc.

        try:
            post = frontmatter.load(str(skill_path))
            meta = dict(post.metadata)
            body = post.content

            # Extract L2 description: first markdown section (up to ## Detailed Usage)
            description = _extract_first_section(body)

            manifest = ToolManifest(
                **meta,
                tool_dir=tool_dir,
                markdown_body=body,
                description=description,
            )
            tools[manifest.name] = manifest
            logger.info("Discovered tool: %s (%s)", manifest.name, manifest.category.value)

        except Exception as e:
            logger.error("Failed to load tool from %s: %s", skill_path, e)

    logger.info("Discovered %d tools", len(tools))
    return tools


def _extract_first_section(markdown: str) -> str:
    """Extract text from start until the first ## heading (exclusive)."""
    lines = markdown.split("\n")
    result = []
    found_first_heading = False

    for line in lines:
        if line.startswith("## ") and found_first_heading:
            break
        if line.startswith("# "):
            found_first_heading = True
        result.append(line)

    return "\n".join(result).strip()
