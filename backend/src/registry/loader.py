"""Layered context loader for SKILL.md files."""

from __future__ import annotations

from .schema import ToolManifest


class SkillLoader:
    """Serves tool context at three detail levels for token efficiency."""

    def __init__(self, tools: dict[str, ToolManifest]):
        self._tools = tools

    def load_index(self) -> str:
        """L1: name + summary for ALL tools (~20 tokens each). Used by Router."""
        return "\n".join(t.l1_text() for t in self._tools.values())

    def load_specs(self, tool_names: list[str]) -> str:
        """L2: structured spec for SELECTED tools (~100 tokens each). Used by Planner."""
        specs = []
        for name in tool_names:
            tool = self._tools.get(name)
            if tool:
                specs.append(tool.l2_text())
        return "\n\n".join(specs)

    def load_full(self, tool_name: str) -> str:
        """L3: entire SKILL.md content for ONE tool. Rarely needed."""
        tool = self._tools.get(tool_name)
        return tool.l3_text() if tool else ""

    def get_tool(self, name: str) -> ToolManifest | None:
        return self._tools.get(name)

    def get_tools(self, names: list[str]) -> list[ToolManifest]:
        return [self._tools[n] for n in names if n in self._tools]

    def all_tools(self) -> list[ToolManifest]:
        return list(self._tools.values())

    def tools_by_category(self, category: str) -> list[ToolManifest]:
        return [t for t in self._tools.values() if t.category.value == category]
