"""Abstract base class for tool executors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Callable, Optional

from backend.src.models.pipeline import ExecutionResult, ExecutionStep


class ToolExecutor(ABC):
    """Base class for executing tool steps in isolated environments."""

    @abstractmethod
    async def execute(
        self,
        step: ExecutionStep,
        tool_dir: str,
        workspace_dir: str,
        on_output: Optional[Callable[[str], None]] = None,
    ) -> ExecutionResult:
        """Execute a single tool step and return the result."""
        ...
