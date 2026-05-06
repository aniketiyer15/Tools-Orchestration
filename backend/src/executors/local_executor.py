"""Execute tools directly in the current Python environment."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Callable, Optional

from backend.src.models.pipeline import ExecutionResult, ExecutionStep, StepStatus

from .base import ToolExecutor

logger = logging.getLogger(__name__)


class LocalExecutor(ToolExecutor):
    """Executes tool steps using the project venv (or current Python)."""

    async def execute(
        self,
        step: ExecutionStep,
        tool_dir: str,
        workspace_dir: str,
        on_output: Optional[Callable[[str], None]] = None,
    ) -> ExecutionResult:
        started_at = datetime.now()
        args = step.render_args(tool_dir, workspace_dir)

        logger.info("Executing [%s]: %s", step.step_id, " ".join(args))

        # Use .venv if it exists, otherwise use current Python
        import sys
        from pathlib import Path

        venv_python = Path(sys.executable).parent.parent / ".venv" / "bin" / "python"
        # Also check a few other common locations
        for candidate in [venv_python, Path.home() / "tools-env" / "bin" / "python"]:
            if candidate.exists() and args and args[0] == "python":
                args = [str(candidate)] + list(args[1:])
                break

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tool_dir or workspace_dir,  # tool_dir for local imports
            )
            stdout, stderr = await proc.communicate()
            completed_at = datetime.now()

            return ExecutionResult(
                step_id=step.step_id,
                tool_name=step.tool_name,
                step_name=step.step_name,
                status=StepStatus.COMPLETED if proc.returncode == 0 else StepStatus.FAILED,
                returncode=proc.returncode,
                stdout=stdout.decode("utf-8", errors="replace"),
                stderr=stderr.decode("utf-8", errors="replace"),
                started_at=started_at,
                completed_at=completed_at,
                duration_seconds=(completed_at - started_at).total_seconds(),
            )
        except Exception as e:
            return ExecutionResult(
                step_id=step.step_id,
                tool_name=step.tool_name,
                step_name=step.step_name,
                status=StepStatus.FAILED,
                returncode=-1,
                stderr=str(e),
                started_at=started_at,
                completed_at=datetime.now(),
                duration_seconds=0,
            )
