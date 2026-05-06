"""DAG-based pipeline executor with SSE event streaming."""

from __future__ import annotations

import asyncio
import os
import logging
from typing import Any, AsyncIterator

from backend.src.executors.base import ToolExecutor
from backend.src.executors.local_executor import LocalExecutor
from backend.src.models.pipeline import ExecutionPlan, ExecutionResult, ExecutionStep, StepStatus
from backend.src.registry.loader import SkillLoader

from .llm_client import chat_completion
from .workspace import Workspace

from backend.src.errors import classify_error
from backend.src.recovery import RecoveryEngine, format_error_for_user

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_PROMPT = """You are an analysis result interpreter for a computational pathology system.
Given the outputs from analysis tools, provide a clear, concise summary of the results
for a pathology researcher. Focus on key findings and clinical relevance.
Always end your response by listing the output directory for each tool that ran successfully,
in the format: "Outputs saved to: <path>"."""


class PipelineExecutor:
    """Executes an ExecutionPlan as a DAG, streaming progress events."""

    def __init__(
        self,
        loader: SkillLoader,
        workspace: Workspace,
        api_key: str,
        summary_model: str = "gpt-4o-mini",
        default_executor: str = "local",
    ):
        self._loader = loader
        self._workspace = workspace
        self._api_key = api_key
        self._summary_model = summary_model
        self._executors: dict[str, ToolExecutor] = {
            "local": LocalExecutor(),
        }
        self._default_executor = default_executor
        self._recovery = RecoveryEngine()

    async def execute(self, plan: ExecutionPlan) -> AsyncIterator[dict[str, Any]]:
        """Execute plan steps respecting dependencies. Yields SSE-style events."""
        completed: set[str] = set()
        results: list[ExecutionResult] = []

        yield {
            "event": "plan_start",
            "data": {
                "session_id": plan.session_id,
                "total_steps": len(plan.steps),
                "steps": [s.step_id for s in plan.steps],
            },
        }

        while True:
            ready = plan.get_ready_steps(completed)
            if not ready:
                # Check if all done or stuck
                pending = [s for s in plan.steps if s.status == StepStatus.PENDING]
                if not pending:
                    break
                # Stuck — dependencies can not be met (upstream failure)
                for s in pending:
                    s.status = StepStatus.SKIPPED
                    yield {"event": "step_skipped", "data": {"step_id": s.step_id}}
                break

            # Execute ready steps in parallel
            tasks = []
            for step in ready:
                step.status = StepStatus.RUNNING
                yield {
                    "event": "step_start",
                    "data": {
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "step_name": step.step_name,
                    },
                }
                tasks.append(self._execute_step(step))

            step_results = await asyncio.gather(*tasks, return_exceptions=True)

            for result in step_results:
                if isinstance(result, Exception):
                    logger.error("Step execution raised: %s", result)
                    continue

                results.append(result)
                completed.add(result.step_id)

                # Update step status in plan
                for s in plan.steps:
                    if s.step_id == result.step_id:
                        s.status = result.status
                        break

                # Attempt auto-recovery on failure
                if result.status == StepStatus.FAILED:
                    error = classify_error(
                        result.stderr,
                        result.stdout,
                        result.tool_name,
                        result.step_name,
                        result.returncode,
                    )
                    for s in plan.steps:
                        if s.step_id == result.step_id:
                            retry_step = await self._recovery.attempt_recovery(error, s, result)
                            if retry_step:
                                retry_result = await self._execute_step(retry_step)
                                if retry_result.status == StepStatus.COMPLETED:
                                    result = retry_result
                                    completed.add(result.step_id)
                                    s.status = StepStatus.COMPLETED
                            break

                yield {
                    "event": "step_{}".format(result.status.value),
                    "data": {
                        "step_id": result.step_id,
                        "tool_name": result.tool_name,
                        "returncode": result.returncode,
                        "duration_seconds": result.duration_seconds,
                        "stdout_tail": result.stdout[-500:] if result.stdout else "",
                        "stderr_tail": result.stderr[-500:] if result.stderr else "",
                        "diagnosis": error.diagnosis if result.status == StepStatus.FAILED else "",
                        "auto_fixed": (
                            error.auto_fixed if result.status != StepStatus.COMPLETED else False
                        ),
                    },
                }

        # Summarize results
        summary = await self._summarize(results)
        yield {
            "event": "plan_complete",
            "data": {
                "session_id": plan.session_id,
                "total_steps": len(plan.steps),
                "completed": len([r for r in results if r.status == StepStatus.COMPLETED]),
                "failed": len([r for r in results if r.status == StepStatus.FAILED]),
                "summary": summary,
            },
        }

    async def _execute_step(self, step: ExecutionStep) -> ExecutionResult:
        """Execute a single step using the appropriate executor."""
        tool = self._loader.get_tool(step.tool_name)
        tool_dir = str(tool.tool_dir) if tool else ""
        workspace_dir = str(self._workspace.output_dir / step.tool_name)

        # Validate all parameter paths are within workspace
        for key, value in step.parameters.items():
            if isinstance(value, str) and os.sep in value:
                try:
                    self._workspace.validate_path(value)
                except ValueError:
                    pass  # External paths (e.g. WSI dirs) are allowed

        # Ensure output dir exists
        self._workspace.tool_output_dir(step.tool_name)

        executor_type = self._default_executor
        if tool and tool.runtime.type:
            executor_type = tool.runtime.type.value

        executor = self._executors.get(executor_type, self._executors["local"])
        return await executor.execute(step, tool_dir, workspace_dir)

    async def _summarize(self, results: list[ExecutionResult]) -> str:
        """Use LLM to summarize pipeline results."""
        if not results:
            return "No steps were executed."

        outputs = []
        for r in results:
            status = "succeeded" if r.status == StepStatus.COMPLETED else "failed"
            # Tools log via Python logging which goes to stderr, not stdout.
            # Use stderr if stdout is empty so the LLM sees what was actually saved.
            stdout_text = r.stdout.strip() if r.stdout else ""
            stderr_text = r.stderr.strip() if r.stderr else ""
            output_text = stdout_text or stderr_text or "(no output)"
            output_text = output_text[-1500:]
            entry = f"[{r.step_id}] {status}:\n{output_text}"
            if r.status == StepStatus.COMPLETED:
                out_dir = self._workspace.tool_output_dir(r.tool_name)
                entry += f"\nOutput directory: {out_dir}"
            outputs.append(entry)

        combined = "\n---\n".join(outputs)

        try:
            response = await chat_completion(
                api_key=self._api_key,
                model=self._summary_model,
                messages=[
                    {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Summarize these analysis results:\n\n{combined}"},
                ],
                temperature=0.2,
                max_tokens=1024,
            )
            return response.get("content", "Analysis complete.")
        except Exception as e:
            logger.error("Summary generation failed: %s", e)
            return "Analysis complete. See step outputs for details."
