"""Pydantic models for SKILL.md frontmatter validation."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class ToolCategory(str, Enum):
    PREPROCESSING = "preprocessing"
    HANDCRAFTED = "handcrafted"
    FOUNDATION = "foundation"
    SPATIAL = "spatial"
    AGGREGATION = "aggregation"
    SURVIVAL = "survival"
    UTILITY = "utility"


class InputType(str, Enum):
    DIRECTORY = "directory"
    FILE = "file"
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"


class RuntimeType(str, Enum):
    LOCAL = "local"


class ToolInput(BaseModel):
    name: str
    type: InputType
    description: str = ""
    required: bool = True
    default: Optional[str] = None
    source_tools: list[str] = Field(default_factory=list)


class ToolOutput(BaseModel):
    name: str
    type: InputType  # reuse: directory or file
    description: str = ""
    format: str = ""  # csv, png, h5, json, etc.
    columns: list[str] = Field(default_factory=list)


class RuntimeConfig(BaseModel):
    type: RuntimeType = RuntimeType.LOCAL
    env_name: str = ""
    python: str = ""
    gpu_required: bool = False
    gpu_memory_mb: int = 0
    estimated_runtime_minutes: int = 0


class StepConfig(BaseModel):
    name: str
    command: str
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)


class PipelineHints(BaseModel):
    typical_predecessors: list[str] = Field(default_factory=list)
    typical_successors: list[str] = Field(default_factory=list)
    mutually_exclusive_with: list[str] = Field(default_factory=list)


class ToolManifest(BaseModel):
    """Validated representation of a SKILL.md frontmatter."""

    name: str
    version: str = "1.0.0"
    display_name: str = ""
    summary: str = ""
    description: str = ""  # populated from markdown body L2
    category: ToolCategory = ToolCategory.UTILITY

    inputs: list[ToolInput] = Field(default_factory=list)
    outputs: list[ToolOutput] = Field(default_factory=list)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    steps: list[StepConfig] = Field(default_factory=list)

    depends_on: list[str] = Field(default_factory=list)
    pipeline_hints: PipelineHints = Field(default_factory=PipelineHints)

    # Set by the registry after loading (not from frontmatter)
    tool_dir: Path = Field(default=Path("."), exclude=True)
    markdown_body: str = Field(default="", exclude=True)

    def l1_text(self) -> str:
        """Layer 1: name + summary (~20 tokens). Used by Router."""
        return f"- {self.name}: {self.summary}"

    def l2_text(self) -> str:
        """Layer 2: structured spec (~100 tokens). Used by Planner."""
        inputs_str = ", ".join(
            f"{i.name} ({i.type.value}, {'required' if i.required else 'optional'})"
            for i in self.inputs
        )
        outputs_str = ", ".join(f"{o.name} ({o.format})" for o in self.outputs)
        deps_str = ", ".join(self.depends_on) if self.depends_on else "none"

        lines = [
            f"### {self.display_name or self.name} (tool_name: {self.name})",
            self.summary,
            f"**Inputs:** {inputs_str}" if inputs_str else "",
            f"**Outputs:** {outputs_str}" if outputs_str else "",
            f"**Depends on:** {deps_str}",
            f"**GPU:** {'required' if self.runtime.gpu_required else 'not required'}",
        ]
        if self.description:
            lines.append(f"\n{self.description}")
        return "\n".join(line for line in lines if line)

    def l3_text(self) -> str:
        """Layer 3: full SKILL.md content. Rarely needed."""
        return self.markdown_body
