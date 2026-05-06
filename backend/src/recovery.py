"""Auto-recovery engine — attempts to fix errors before giving up."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from backend.src.errors import ErrorCategory, RecoveryAction, ToolError, classify_error
from backend.src.models.pipeline import ExecutionResult, ExecutionStep, StepStatus

logger = logging.getLogger(__name__)

# Max retries per step
MAX_RETRIES = 2


class RecoveryEngine:
    """Attempts automatic recovery from tool errors."""

    async def attempt_recovery(
        self, error: ToolError, step: ExecutionStep, result: ExecutionResult,
    ) -> Optional[ExecutionStep]:
        """Try to auto-fix the error. Returns a modified step to retry, or None."""

        if RecoveryAction.AUTO_FIX not in error.recovery_actions:
            return None

        if error.category == ErrorCategory.ENVIRONMENT:
            return await self._fix_environment(error, step)
        elif error.category == ErrorCategory.RUNTIME:
            return await self._fix_runtime(error, step)
        elif error.category == ErrorCategory.LLM:
            return await self._fix_llm(error, step)

        return None

    async def _fix_environment(self, error: ToolError, step: ExecutionStep) -> Optional[ExecutionStep]:
        """Try to install missing package."""

        if "not installed" in error.diagnosis.lower() and error.fix_commands:
            # Try pip install
            pip_cmd = error.fix_commands[0]  # e.g. "pip install module_name"
            logger.info("Auto-fix: running '%s' in env '%s'", pip_cmd, step.env_name)
            parts = pip_cmd.split()
            cmd = parts
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            if proc.returncode == 0:
                error.auto_fixed = True
                error.auto_fix_detail = "Installed missing package via '{}'.".format(pip_cmd)
                return step
            return None

        return None

    async def _fix_runtime(self, error: ToolError, step: ExecutionStep) -> Optional[ExecutionStep]:
        """Try GPU fallback or batch size reduction."""

        if "out of memory" in error.diagnosis.lower():
            # Try with CPU fallback
            new_step = step.model_copy(deep=True)
            old_cmd = new_step.command_template
            if "--gpu" in old_cmd:
                new_step.command_template = old_cmd.replace("--gpu ${gpu}", "--gpu -1")
                new_step.command_template = new_step.command_template.replace("--gpu 0", "--gpu -1")
                error.auto_fixed = True
                error.auto_fix_detail = "Retrying with CPU (--gpu -1) after GPU OOM."
                logger.info("Auto-fix: switching to CPU for %s", step.step_id)
                return new_step

            if "--batch_size" in old_cmd:
                import re
                match = re.search(r"--batch_size\s+(\d+)", old_cmd)
                if match:
                    old_bs = int(match.group(1))
                    new_bs = max(1, old_bs // 2)
                    new_step.command_template = old_cmd.replace(
                        "--batch_size {}".format(old_bs),
                        "--batch_size {}".format(new_bs),
                    )
                    error.auto_fixed = True
                    error.auto_fix_detail = "Reduced batch size from {} to {}.".format(old_bs, new_bs)
                    return new_step

        if "no gpu available" in error.diagnosis.lower():
            new_step = step.model_copy(deep=True)
            new_step.command_template = new_step.command_template.replace("--gpu ${gpu}", "--gpu -1")
            new_step.command_template = new_step.command_template.replace("--gpu 0", "--gpu -1")
            error.auto_fixed = True
            error.auto_fix_detail = "No GPU found. Retrying on CPU."
            return new_step

        return None

    async def _fix_llm(self, error: ToolError, step: ExecutionStep) -> Optional[ExecutionStep]:
        """Retry LLM calls after rate limit with delay."""
        if "rate limit" in error.diagnosis.lower():
            logger.info("Auto-fix: waiting 10s for rate limit cooldown")
            await asyncio.sleep(10)
            error.auto_fixed = True
            error.auto_fix_detail = "Waited for rate limit cooldown."
            return step
        return None


def format_error_for_user(error: ToolError) -> str:
    """Format a ToolError into a user-friendly message."""
    lines = []
    lines.append("**Error in {}{}**".format(
        error.tool_name,
        " ({})".format(error.step_name) if error.step_name else "",
    ))
    lines.append(error.diagnosis)

    if error.auto_fixed:
        lines.append("")
        lines.append("Auto-fix applied: {}".format(error.auto_fix_detail))

    if error.fix_commands and not error.auto_fixed:
        lines.append("")
        lines.append("Suggested fix:")
        for cmd in error.fix_commands:
            lines.append("```\n{}\n```".format(cmd))

    if error.stderr_snippet and not error.auto_fixed:
        # Show a truncated snippet
        snippet = error.stderr_snippet.strip()
        if len(snippet) > 200:
            snippet = "..." + snippet[-200:]
        lines.append("")
        lines.append("Details: `{}`".format(snippet.replace("\n", " | ")))

    return "\n".join(lines)
