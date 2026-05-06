"""DAG validation for tool dependencies."""

from __future__ import annotations

import logging
from collections import defaultdict

from .schema import ToolManifest

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    pass


def validate_dag(tools: dict[str, ToolManifest]) -> list[str]:
    """Validate tool dependency graph. Returns list of warnings (raises on errors)."""
    warnings: list[str] = []

    # Build adjacency list
    graph: dict[str, list[str]] = defaultdict(list)
    for name, tool in tools.items():
        for dep in tool.depends_on:
            if dep not in tools:
                warnings.append(f"Tool {name} depends on unknown tool {dep}")
            else:
                graph[dep].append(name)

    # Check for cycles via DFS
    visited: set[str] = set()
    in_stack: set[str] = set()

    def _has_cycle(node: str) -> bool:
        visited.add(node)
        in_stack.add(node)
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                if _has_cycle(neighbor):
                    return True
            elif neighbor in in_stack:
                raise ValidationError(f"Dependency cycle detected involving {node} -> {neighbor}")
        in_stack.discard(node)
        return False

    for tool_name in tools:
        if tool_name not in visited:
            _has_cycle(tool_name)

    # Validate step dependencies within each tool
    for name, tool in tools.items():
        step_names = {s.name for s in tool.steps}
        for step in tool.steps:
            for dep in step.depends_on:
                if dep not in step_names:
                    warnings.append(f"Tool {name} step {step.name} depends on unknown step {dep}")

    if warnings:
        for w in warnings:
            logger.warning(w)

    logger.info("DAG validation passed (%d tools, %d warnings)", len(tools), len(warnings))
    return warnings
