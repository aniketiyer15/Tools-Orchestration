"""Deterministic parameter resolver — no LLM calls.

Fills tool parameters using four passes:
  1. Extract paths/values from the user query (regex)
  2. Wire upstream tool outputs to downstream inputs (depends_on)
  3. Auto-generate output directories under workspace
  4. Apply SKILL.md defaults for anything still missing
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from backend.src.registry.schema import ToolManifest

logger = logging.getLogger(__name__)

# ── Regex patterns for extracting values from user queries ─────────────────

_PATH_RE = re.compile(
    r"(?:^|[\s=:,])"          # preceded by whitespace / separator
    r"("
    r"(?:/[\w._~-]+)+/?"      # absolute: /foo/bar or /foo/bar/
    r"|"
    r"(?:~(?:/[\w._~-]+)+/?)" # home-relative: ~/data/slides
    r")",
    re.VERBOSE,
)

_THRESHOLD_RE = re.compile(
    r"(?:threshold|cutoff|confidence)\s*[:=]?\s*([\d.]+)", re.IGNORECASE
)

_INTEGER_RE = re.compile(
    r"(?:patch_size|stride|batch_size|tile_size|num_epochs|mag)\s*[:=]?\s*(\d+)",
    re.IGNORECASE,
)


@dataclass
class MissingParam:
    """A required parameter that could not be resolved."""
    tool_name: str
    param_name: str
    param_type: str
    description: str


class ParamResolver:
    """Fills tool parameters deterministically from query, wiring, and defaults."""

    def __init__(self, tools: dict[str, ToolManifest]):
        self._tools = tools

    def resolve(
        self,
        ordered_tools: list[str],
        user_query: str,
        workspace_dir: str,
    ) -> tuple[dict[str, dict[str, str]], list[MissingParam]]:
        """Resolve parameters for each tool in the plan.

        Args:
            ordered_tools: tool names in execution order (from planner LLM).
            user_query: raw user message (may contain paths, thresholds, etc.).
            workspace_dir: root workspace path for this session.

        Returns:
            (params_by_tool, missing) — params_by_tool maps tool_name -> {param: value},
            missing lists any required params that could not be filled.
        """
        params: dict[str, dict[str, str]] = {t: {} for t in ordered_tools}

        self._pass_extract_from_query(ordered_tools, user_query, params)
        self._pass_wire_upstream(ordered_tools, workspace_dir, params)
        self._pass_output_dirs(ordered_tools, workspace_dir, params)
        self._pass_defaults(ordered_tools, params)

        missing = self._find_missing(ordered_tools, params)
        self._check_pipeline_constraints(ordered_tools, params, missing)

        for tool_name, tool_params in params.items():
            if tool_params:
                logger.info("Resolved params for %s: %s", tool_name, tool_params)

        return params, missing

    # ── Pass 1: Extract values from user query ────────────────────────────

    def _pass_extract_from_query(
        self, ordered_tools: list[str], user_query: str, params: dict[str, dict]
    ) -> None:
        """Parse paths and numeric values from the user's natural language query."""
        paths = _PATH_RE.findall(user_query)
        paths = [p.strip() for p in paths]

        threshold_match = _THRESHOLD_RE.search(user_query)
        integer_matches = dict(_INTEGER_RE.findall(user_query))

        if not paths and not threshold_match and not integer_matches:
            return

        # Identify root tools (no upstream dependency in this plan)
        tools_in_plan = set(ordered_tools)
        root_tools = []
        for name in ordered_tools:
            tool = self._tools.get(name)
            if not tool:
                continue
            has_upstream = any(dep in tools_in_plan for dep in tool.depends_on)
            if not has_upstream:
                root_tools.append(name)

        # Assign user-provided paths to root tools' required dir/file inputs.
        # Each root tool gets the first unassigned path for its primary input.
        # If there's only one path and multiple roots, they all share it.
        used_paths: set[int] = set()
        for tool_name in root_tools:
            tool = self._tools.get(tool_name)
            if not tool:
                continue
            for inp in tool.inputs:
                if inp.required and inp.type.value in ("directory", "file"):
                    if self._is_output_param(inp.name):
                        continue
                    # Find first unused path, or reuse the first if all used
                    idx = next((i for i in range(len(paths)) if i not in used_paths), None)
                    if idx is None and paths:
                        idx = 0  # reuse first path for additional root tools
                    if idx is not None:
                        params[tool_name][inp.name] = paths[idx]
                        used_paths.add(idx)
                    break  # one primary input per root tool

        # Assign threshold values
        if threshold_match:
            for tool_name in ordered_tools:
                tool = self._tools.get(tool_name)
                if not tool:
                    continue
                for inp in tool.inputs:
                    if inp.name in ("threshold", "cutoff", "confidence") and inp.type.value == "float":
                        params[tool_name][inp.name] = threshold_match.group(1)

    # ── Pass 2: Wire upstream outputs to downstream inputs ────────────────

    def _pass_wire_upstream(
        self, ordered_tools: list[str], workspace_dir: str, params: dict[str, dict]
    ) -> None:
        """For tools with depends_on, wire the upstream output dir as the input."""
        tools_in_plan = set(ordered_tools)

        for tool_name in ordered_tools:
            tool = self._tools.get(tool_name)
            if not tool:
                continue

            upstream_in_plan = [dep for dep in tool.depends_on if dep in tools_in_plan]
            if not upstream_in_plan:
                continue

            # Wire upstream outputs to unfilled inputs, matching by type.
            # Upstream tools produce directories, so prefer wiring to directory inputs.
            for upstream in upstream_in_plan:
                upstream_tool = self._tools.get(upstream)
                upstream_output_type = "directory"  # default: tool output dirs
                if upstream_tool and upstream_tool.outputs:
                    upstream_output_type = upstream_tool.outputs[0].type.value

                upstream_output = f"{workspace_dir}/output/{upstream}"
                wired = False

                for inp in tool.inputs:
                    if not inp.required or inp.name in params[tool_name]:
                        continue
                    if self._is_output_param(inp.name):
                        continue
                    # Match type: upstream directory → downstream directory input
                    if inp.type.value == upstream_output_type:
                        params[tool_name][inp.name] = upstream_output
                        logger.info(
                            "Wired %s.%s <- %s output (%s)",
                            tool_name, inp.name, upstream, upstream_output,
                        )
                        wired = True
                        break

                # Fallback: if no type match, wire to first unfilled dir/file input
                if not wired:
                    for inp in tool.inputs:
                        if not inp.required or inp.name in params[tool_name]:
                            continue
                        if self._is_output_param(inp.name):
                            continue
                        if inp.type.value in ("directory", "file"):
                            params[tool_name][inp.name] = upstream_output
                            logger.info(
                                "Wired (fallback) %s.%s <- %s output (%s)",
                                tool_name, inp.name, upstream, upstream_output,
                            )
                            break

    # ── Pass 3: Auto-generate output directories ──────────────────────────

    def _pass_output_dirs(
        self, ordered_tools: list[str], workspace_dir: str, params: dict[str, dict]
    ) -> None:
        """Fill output directory params with workspace paths."""
        for tool_name in ordered_tools:
            tool = self._tools.get(tool_name)
            if not tool:
                continue
            for inp in tool.inputs:
                if inp.name in params[tool_name]:
                    continue
                if inp.type.value == "directory" and self._is_output_param(inp.name):
                    params[tool_name][inp.name] = f"{workspace_dir}/output/{tool_name}"

    # ── Pass 4: Apply SKILL.md defaults ───────────────────────────────────

    def _pass_defaults(self, ordered_tools: list[str], params: dict[str, dict]) -> None:
        """Fill remaining params from SKILL.md default values."""
        for tool_name in ordered_tools:
            tool = self._tools.get(tool_name)
            if not tool:
                continue
            for inp in tool.inputs:
                if inp.name in params[tool_name]:
                    continue
                if inp.default is not None and not inp.default.startswith("${"):
                    params[tool_name][inp.name] = inp.default

    # ── Find missing required params ──────────────────────────────────────

    def _find_missing(
        self, ordered_tools: list[str], params: dict[str, dict]
    ) -> list[MissingParam]:
        """Identify required params that could not be resolved."""
        missing = []
        for tool_name in ordered_tools:
            tool = self._tools.get(tool_name)
            if not tool:
                continue
            for inp in tool.inputs:
                if not inp.required:
                    continue
                if inp.name in params[tool_name]:
                    continue
                # Params with ${TOOL_DIR} defaults are resolved at render time
                if inp.default and inp.default.startswith("${"):
                    continue
                missing.append(MissingParam(
                    tool_name=tool_name,
                    param_name=inp.name,
                    param_type=inp.type.value,
                    description=inp.description,
                ))
        if missing:
            logger.warning(
                "Missing required params: %s",
                [(m.tool_name, m.param_name) for m in missing],
            )
        return missing

    # ── Pipeline-level constraints ────────────────────────────────────────

    def _check_pipeline_constraints(
        self, ordered_tools: list[str], params: dict[str, dict], missing: list[MissingParam]
    ) -> None:
        """Check cross-tool constraints that individual tools can't enforce."""
        tools_in_plan = set(ordered_tools)

        # survival_analysis requires clinical_csv via combine_features
        if "survival_analysis" in tools_in_plan and "combine_features" in tools_in_plan:
            cf_params = params.get("combine_features", {})
            if "clinical_csv" not in cf_params:
                missing.append(MissingParam(
                    tool_name="combine_features",
                    param_name="clinical_csv",
                    param_type="file",
                    description=(
                        "Clinical data CSV with ID, Label, Month columns. "
                        "Required when survival_analysis is in the pipeline."
                    ),
                ))
                logger.warning(
                    "survival_analysis is in the plan but combine_features has no clinical_csv — "
                    "survival analysis needs Label and Month columns from clinical data"
                )

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _is_output_param(name: str) -> bool:
        """Check if a param name looks like an output directory."""
        return name in (
            "output_dir", "save_path", "job_dir", "output_csv",
            "results_dir", "masks_dir", "predictions",
        )
