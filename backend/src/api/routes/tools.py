"""API routes for tool registry."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/tools", tags=["tools"])


@router.get("")
async def list_tools(request: Request):
    """List all registered tools with L1 summaries."""
    registry = request.app.state.registry
    return {
        "tools": [
            {
                "name": t.name,
                "display_name": t.display_name,
                "summary": t.summary,
                "category": t.category.value,
                "inputs": [i.model_dump() for i in t.inputs],
                "outputs": [o.model_dump() for o in t.outputs],
                "runtime": t.runtime.model_dump(),
                "depends_on": t.depends_on,
            }
            for t in registry.loader.all_tools()
        ],
        "total": len(registry),
    }


@router.get("/{tool_name}")
async def get_tool(tool_name: str, request: Request):
    """Get full SKILL.md content for a specific tool."""
    registry = request.app.state.registry
    if tool_name not in registry:
        return {"error": f"Tool {tool_name} not found"}, 404
    tool = registry[tool_name]
    return {
        "name": tool.name,
        "display_name": tool.display_name,
        "summary": tool.summary,
        "category": tool.category.value,
        "inputs": [i.model_dump() for i in tool.inputs],
        "outputs": [o.model_dump() for o in tool.outputs],
        "runtime": tool.runtime.model_dump(),
        "steps": [s.model_dump() for s in tool.steps],
        "depends_on": tool.depends_on,
        "pipeline_hints": tool.pipeline_hints.model_dump(),
        "full_description": tool.l3_text(),
    }
