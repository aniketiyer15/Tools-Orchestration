"""Pipeline planner — LLM picks tool order, ParamResolver fills parameters."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from backend.src.models.pipeline import ExecutionPlan, ExecutionStep
from backend.src.registry.loader import SkillLoader
from backend.src.registry.schema import ToolManifest

from .llm_client import chat_completion
from .param_resolver import ParamResolver

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are a pipeline planner for a computational pathology analysis system.
Given a user query and the selected tools, decide the execution ORDER and DEPENDENCIES.
Do NOT fill in parameter values — those are resolved automatically.

Available tools:
{tool_specs}

Rules:
- Patch extraction must come before any handcrafted feature tools
- TRIDENT handles its own patch extraction (do not add patch_extraction before trident)
- combine_features should come after all feature extraction tools
- survival_analysis requires combine_features output
"""

# Function schema — only asks for ordering and deps, NOT parameters
CREATE_PIPELINE_FUNCTION = {
    "type": "function",
    "function": {
        "name": "create_pipeline",
        "description": "Create an ordered execution plan. Only specify tool order and dependencies.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool_name": {
                                "type": "string",
                                "description": "The snake_case tool name.",
                            },
                            "depends_on_tools": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Tool names this step must wait for.",
                            },
                        },
                        "required": ["tool_name"],
                    },
                },
                "summary": {
                    "type": "string",
                    "description": "Brief description of the pipeline.",
                },
            },
            "required": ["steps", "summary"],
        },
    },
}


class PipelinePlanner:
    """LLM decides tool order; ParamResolver fills parameters deterministically."""

    def __init__(self, loader: SkillLoader, api_key: str, model: str = "gpt-4o"):
        self._loader = loader
        self._api_key = api_key
        self._model = model
        self._resolver = ParamResolver(
            {t.name: t for t in loader.all_tools()}
        )

    async def plan(
        self, user_query: str, selected_tools: list[str], workspace_dir: str, file_context: str = ""
    ) -> tuple:
        """Generate an execution plan. Returns (plan, summary)."""
        tool_specs = self._loader.load_specs(selected_tools)
        system = PLANNER_SYSTEM_PROMPT.replace("{tool_specs}", tool_specs)
        if file_context:
            system += "\n\n## Available Data:\n" + file_context

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_query},
        ]

        response = await chat_completion(
            api_key=self._api_key,
            model=self._model,
            messages=messages,
            tools=[CREATE_PIPELINE_FUNCTION],
            temperature=0.1,
            max_tokens=1024,
        )

        session_id = str(uuid.uuid4())[:8]

        if response["type"] == "function_call" and response["name"] == "create_pipeline":
            args = response["arguments"]
            summary = args.get("summary", "")
            llm_steps = args.get("steps", [])

            # Extract ordered tool list from LLM response
            ordered_tools = [s["tool_name"] for s in llm_steps if s.get("tool_name")]
            # Ensure all selected tools are included (LLM may drop some)
            for t in selected_tools:
                if t not in ordered_tools:
                    ordered_tools.append(t)

            # Deterministic param resolution — no LLM involved
            params_by_tool, missing = self._resolver.resolve(
                ordered_tools, user_query, workspace_dir
            )

            if missing:
                missing_desc = ", ".join(
                    f"{m.tool_name}.{m.param_name}" for m in missing
                )
                logger.warning("Missing params after resolution: %s", missing_desc)

            steps = self._build_steps(llm_steps, ordered_tools, workspace_dir, params_by_tool)
            plan = ExecutionPlan(session_id=session_id, steps=steps)
            logger.info("Planner created %d steps: %s", len(steps), summary)
            return plan, summary

        text = response.get(
            "content", "I can help with pathology analysis. Try asking me to run a specific tool."
        )
        logger.info("Planner returned text response")
        return ExecutionPlan(session_id=session_id), text

    def _build_steps(
        self,
        llm_steps: list[dict],
        ordered_tools: list[str],
        workspace_dir: str,
        params_by_tool: dict[str, dict[str, str]],
    ) -> list[ExecutionStep]:
        """Convert LLM ordering + resolved params into ExecutionStep objects."""
        execution_steps: list[ExecutionStep] = []

        # Build a lookup for LLM-provided depends_on
        llm_deps = {}
        for s in llm_steps:
            name = s.get("tool_name", "")
            llm_deps[name] = s.get("depends_on_tools", [])

        for tool_name in ordered_tools:
            tool = self._loader.get_tool(tool_name)
            if not tool:
                logger.warning("Unknown tool in plan: %s", tool_name)
                continue
            
            params = params_by_tool.get(tool_name, {})
            in_plan = set(ordered_tools)
            dep_tools = [t for t in llm_deps.get(tool_name, []) if t in in_plan]
            #dep_tools = llm_deps.get(tool_name, [])

            # Also use SKILL.md depends_on for structural deps
            for dep in tool.depends_on:
                if dep in set(ordered_tools) and dep not in dep_tools:
                    dep_tools.append(dep)

            logger.info("Resolved params for %s: %s", tool_name, params)

            for step_config in tool.steps:
                dep_step_ids = []
                for dep in step_config.depends_on:
                    dep_step_ids.append(f"{tool_name}.{dep}")
                for dep_tool in dep_tools:
                    dep_manifest = self._loader.get_tool(dep_tool)
                    if dep_manifest and dep_manifest.steps:
                        last_step = dep_manifest.steps[-1]
                        dep_step_ids.append(f"{dep_tool}.{last_step.name}")

                defaults = {inp.name: inp.default for inp in tool.inputs if inp.default is not None}
                execution_steps.append(
                    ExecutionStep(
                        tool_name=tool_name,
                        step_name=step_config.name,
                        command_template=step_config.command,
                        parameters=params,
                        depends_on=dep_step_ids,
                        env_name=tool.runtime.env_name,
                        input_defaults=defaults,
                    )
                )

        return execution_steps
