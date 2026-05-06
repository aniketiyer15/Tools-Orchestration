"""Chat API with SSE streaming, session memory, and error handling."""

from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from backend.src.config import settings
from backend.src.errors import classify_error
from backend.src.recovery import format_error_for_user
from backend.src.session import SessionMemory
from backend.src.orchestrator.executor import PipelineExecutor
from backend.src.orchestrator.planner import PipelinePlanner
from backend.src.orchestrator.router import ToolRouter
from backend.src.orchestrator.workspace import Workspace

logger = logging.getLogger(__name__)


def _build_file_context(cohort_directories: str, known_paths: dict) -> str:
    """Build file context string for the planner LLM."""
    lines = []
    if cohort_directories:
        lines.append("Data locations (use these actual paths):")
        for entry in cohort_directories.split(","):
            entry = entry.strip()
            if ":" in entry:
                name, path_str = entry.split(":", 1)
                lines.append(f"  - Cohort '{name.strip()}': {path_str.strip()}/")
                # List files if the directory exists
                import os as _os

                cpath = path_str.strip()
                if _os.path.isdir(cpath):
                    for f in sorted(_os.listdir(cpath))[:5]:
                        lines.append(f"    - {cpath}/{f}")
    if known_paths:
        lines.append("Previously generated outputs:")
        for k, v in list(known_paths.items())[:5]:
            lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


@router.post("")
async def chat(req: ChatRequest, request: Request):
    """Non-streaming chat with session memory."""
    registry = request.app.state.registry
    session = SessionMemory.get_or_create(settings.workspaces_dir, req.session_id)
    session.add_message("user", req.message)

    try:
        tool_router = ToolRouter(registry.loader, settings.openai_api_key, settings.router_model)
        # Pass session context so router knows what's already been done
        query_with_context = req.message
        router_ctx = session.context_for_router()
        if router_ctx:
            query_with_context = "{}\n\n{}".format(req.message, router_ctx)

        tool_names, reasoning = await tool_router.select_tools(query_with_context)
    except Exception as e:
        error = classify_error(str(e), "", "router", "select_tools")
        msg = format_error_for_user(error)
        session.add_message("assistant", msg)
        session.save(settings.workspaces_dir)
        return {"error": True, "session_id": session.session_id, "response": msg}

    if not tool_names:
        msg = (
            reasoning
            or "I can help with computational pathology analysis. Try asking me to run a specific tool."
        )
        session.add_message("assistant", msg)
        session.save(settings.workspaces_dir)
        return {"session_id": session.session_id, "response": msg, "selected_tools": []}

    try:
        workspace = Workspace(settings.workspaces_dir, session.session_id)
        planner = PipelinePlanner(registry.loader, settings.openai_api_key, settings.planner_model)
        # Pass session context so planner knows about previous outputs
        planner_query = req.message
        planner_ctx = session.context_for_planner()
        if planner_ctx:
            planner_query = "{}\n\n{}".format(req.message, planner_ctx)

        plan, summary = await planner.plan(planner_query, tool_names, str(workspace.root))
    except Exception as e:
        error = classify_error(str(e), "", "planner", "plan")
        msg = format_error_for_user(error)
        session.add_message("assistant", msg)
        session.save(settings.workspaces_dir)
        return {"error": True, "session_id": session.session_id, "response": msg}

    try:
        executor = PipelineExecutor(
            registry.loader,
            workspace,
            settings.openai_api_key,
            settings.summary_model,
            settings.default_executor,
        )

        events = []
        async for event in executor.execute(plan):
            events.append(event)

            # Record tool outputs in session memory
            if event.get("event") == "step_completed":
                data = event.get("data", {})
                tool_name = data.get("tool_name", "")
                tool = registry.loader.get_tool(tool_name)
                if tool:
                    output_paths = {}
                    for out in tool.outputs:
                        out_dir = str(workspace.tool_output_dir(tool_name) / out.name)
                        output_paths[out.name] = out_dir
                    session.record_tool_output(
                        tool_name=tool_name,
                        step_name=data.get("step_name", ""),
                        parameters=data.get("parameters", {}),
                        output_paths=output_paths,
                        status="completed",
                    )

        final_summary = summary
        for e in reversed(events):
            if e.get("event") == "plan_complete":
                final_summary = e["data"].get("summary", summary)
                break

        session.add_message("assistant", final_summary)
        session.save(settings.workspaces_dir)

        return {
            "session_id": session.session_id,
            "selected_tools": tool_names,
            "plan_summary": summary,
            "response": final_summary,
            "events": events,
        }
    except Exception as e:
        error = classify_error(str(e), "", "executor", "execute")
        msg = format_error_for_user(error)
        session.add_message("assistant", msg)
        session.save(settings.workspaces_dir)
        return {"error": True, "session_id": session.session_id, "response": msg}


@router.post("/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """Streaming chat with session memory."""
    registry = request.app.state.registry

    async def event_generator():
        session = SessionMemory.get_or_create(settings.workspaces_dir, req.session_id)
        session.add_message("user", req.message)

        # Emit session_id so frontend can persist it
        yield {
            "event": "session",
            "data": json.dumps({"session_id": session.session_id}),
        }

        # Phase 1: Route
        try:
            tool_router = ToolRouter(
                registry.loader, settings.openai_api_key, settings.router_model
            )
            query_with_context = req.message
            router_ctx = session.context_for_router()
            if router_ctx:
                query_with_context = "{}\n\n{}".format(req.message, router_ctx)
            tool_names, reasoning = await tool_router.select_tools(query_with_context)
        except Exception as e:
            error = classify_error(str(e), "", "router", "select_tools")
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "message": format_error_for_user(error),
                        "category": error.category.value,
                        "fix_commands": error.fix_commands,
                    }
                ),
            }
            yield {"event": "done", "data": json.dumps({"session_id": session.session_id})}
            session.add_message("assistant", format_error_for_user(error))
            session.save(settings.workspaces_dir)
            return

        yield {
            "event": "tools_selected",
            "data": json.dumps({"tools": tool_names, "reasoning": reasoning}),
        }

        # If no tools selected, this is a conversational query — respond with LLM
        if not tool_names:
            from backend.src.orchestrator.llm_client import chat_completion

            try:
                tool_index = registry.loader.load_index()
                conv_response = await chat_completion(
                    api_key=settings.openai_api_key,
                    model=settings.summary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful computational pathology assistant. Available tools:\n"
                            + tool_index
                            + "\nAnswer the user concisely.",
                        },
                        {"role": "user", "content": req.message},
                    ],
                    temperature=0.3,
                    max_tokens=512,
                )
                response_text = conv_response.get(
                    "content",
                    "I can help with histopathology analysis. Try asking me to run a specific tool.",
                )
            except Exception:
                response_text = "I can help you analyze histopathology images. I have 13 tools available including: patch extraction, tumor detection, mitosis counting, tubule analysis, nuclear features, collagen analysis, virtual mIF, spatial TIL, foundation model features, MIL aggregation, and survival analysis."

            logger.info(
                "SSE SENDING message event, content length: %d, first 100 chars: %s",
                len(response_text),
                response_text[:100],
            )
            yield {
                "event": "message",
                "data": json.dumps({"content": response_text, "role": "assistant"}),
            }
            session.add_message("assistant", response_text)
            session.save(settings.workspaces_dir)
            yield {"event": "done", "data": json.dumps({"session_id": session.session_id})}
            return

        # Phase 2: Plan
        try:
            workspace = Workspace(settings.workspaces_dir, session.session_id)
            planner = PipelinePlanner(
                registry.loader, settings.openai_api_key, settings.planner_model
            )
            planner_query = req.message
            planner_ctx = session.context_for_planner()
            if planner_ctx:
                planner_query = "{}\n\n{}".format(req.message, planner_ctx)
            file_ctx = _build_file_context(settings.cohort_directories, session.known_paths)
            plan, summary = await planner.plan(
                planner_query, tool_names, str(workspace.root), file_context=file_ctx
            )
        except Exception as e:
            logger.exception("Planner failed: %s", e)
            error = classify_error(str(e), "", "planner", "plan")
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "message": format_error_for_user(error),
                        "category": error.category.value,
                        "fix_commands": error.fix_commands,
                    }
                ),
            }
            yield {"event": "done", "data": json.dumps({"session_id": session.session_id})}
            session.add_message("assistant", format_error_for_user(error))
            session.save(settings.workspaces_dir)
            return

        yield {
            "event": "plan_created",
            "data": json.dumps(
                {
                    "summary": summary,
                    "steps": [s.step_id for s in plan.steps],
                }
            ),
        }

        # Phase 3: Execute
        try:
            executor = PipelineExecutor(
                registry.loader,
                workspace,
                settings.openai_api_key,
                settings.summary_model,
                settings.default_executor,
            )

            executor_events = []
            async for event in executor.execute(plan):
                executor_events.append(event)
                yield {
                    "event": event.get("event", "message"),
                    "data": json.dumps(event.get("data", {})),
                }

                # Record outputs in session memory
                if event.get("event") == "step_completed":
                    data = event.get("data", {})
                    tool_name = data.get("tool_name", "")
                    tool = registry.loader.get_tool(tool_name)
                    if tool:
                        output_paths = {}
                        for out in tool.outputs:
                            output_paths[out.name] = str(
                                workspace.tool_output_dir(tool_name) / out.name
                            )
                        session.record_tool_output(
                            tool_name=tool_name,
                            step_name=data.get("step_name", ""),
                            parameters={},
                            output_paths=output_paths,
                        )

        except Exception as e:
            logger.exception("Executor failed: %s", e)
            error = classify_error(str(e), "", "executor", "execute")
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "message": format_error_for_user(error),
                        "category": error.category.value,
                    }
                ),
            }

        # Send final summary as a message the frontend can display
        final_summary = ""
        for event_entry in reversed(executor_events):
            if event_entry.get("event") == "plan_complete":
                final_summary = event_entry.get("data", {}).get("summary", "")
                break

        if final_summary:
            session.add_message("assistant", final_summary)
            yield {
                "event": "message",
                "data": json.dumps({"content": final_summary, "role": "assistant"}),
            }

        session.save(settings.workspaces_dir)
        yield {"event": "done", "data": json.dumps({"session_id": session.session_id})}

    return EventSourceResponse(event_generator())


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session history and tool outputs."""
    session = SessionMemory.load(settings.workspaces_dir, session_id)
    if not session:
        return {"error": "Session not found"}, 404
    return {
        "session_id": session.session_id,
        "created_at": session.created_at,
        "message_count": len(session.messages),
        "messages": session.recent_messages(20),
        "tools_run": [
            {
                "tool": t.tool_name,
                "status": t.status,
                "outputs": t.output_paths,
                "timestamp": t.timestamp,
            }
            for t in session.tool_history
        ],
        "known_paths": session.known_paths,
    }
