"""Persistent session memory — tracks conversation history, tool outputs, and workspace state."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ToolOutput(BaseModel):
    """Record of a single tool execution and its outputs."""

    tool_name: str
    step_name: str
    timestamp: str = ""
    status: str = "completed"
    parameters: Dict[str, Any] = Field(default_factory=dict)
    output_paths: Dict[str, str] = Field(default_factory=dict)  # output_name -> path
    summary: str = ""


class SessionMemory(BaseModel):
    """Persistent memory for a conversation session."""

    session_id: str
    created_at: str = ""
    workspace_dir: str = ""
    messages: List[Dict[str, str]] = Field(default_factory=list)  # role + content
    tool_history: List[ToolOutput] = Field(default_factory=list)
    known_paths: Dict[str, str] = Field(default_factory=dict)  # semantic name -> path

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content, "ts": datetime.now().isoformat()})

    def record_tool_output(
        self,
        tool_name: str,
        step_name: str,
        parameters: Dict[str, Any],
        output_paths: Dict[str, str],
        status: str = "completed",
        summary: str = "",
    ):
        """Record what a tool produced and where."""
        entry = ToolOutput(
            tool_name=tool_name,
            step_name=step_name,
            timestamp=datetime.now().isoformat(),
            status=status,
            parameters=parameters,
            output_paths=output_paths,
            summary=summary,
        )
        self.tool_history.append(entry)

        # Update known paths — downstream tools can reference these
        for name, path in output_paths.items():
            key = "{}.{}".format(tool_name, name)
            self.known_paths[key] = path
            # Store by output name directly (e.g. "patches_dir", "features_csv")
            self.known_paths[name] = path

        # Register aliases so downstream tools find outputs by their input param names
        self._apply_path_aliases(tool_name, output_paths)

    # Alias table: maps each tool's output names to downstream input parameter names.
    # Adding a new tool? Just add an entry here. No other code changes needed.
    _PATH_ALIASES: Dict[str, Dict[str, List[str]]] = {
        "patch_extraction": {"patches_dir": ["patients_folder_path", "input_dir"]},
        "trident": {"features_dir": ["feats_path"]},
        "combine_features": {"combined_csv": ["train_csv"]},
        "hovernet": {"results_dir": ["hovernet_results"]},
        "mil": {"aggregated_csv": ["train_csv"]},
    }

    def _apply_path_aliases(self, tool_name: str, output_paths: Dict[str, str]):
        for output_name, aliases in self._PATH_ALIASES.get(tool_name, {}).items():
            if output_name in output_paths:
                for alias in aliases:
                    self.known_paths[alias] = output_paths[output_name]

    def get_output_path(self, tool_name: str, output_name: str) -> Optional[str]:
        """Get a specific output path from a previous tool run."""
        key = "{}.{}".format(tool_name, output_name)
        return self.known_paths.get(key)

    def get_latest_output(self, tool_name: str) -> Optional[ToolOutput]:
        """Get the most recent output from a specific tool."""
        for entry in reversed(self.tool_history):
            if entry.tool_name == tool_name and entry.status == "completed":
                return entry
        return None

    def has_run(self, tool_name: str) -> bool:
        """Check if a tool has been successfully run in this session."""
        return any(t.tool_name == tool_name and t.status == "completed" for t in self.tool_history)

    def context_for_planner(self, max_chars: int = 500) -> str:
        """Compact context for planner — only known paths, no verbose history.
        Budget: ~100-150 tokens max."""
        if not self.known_paths:
            return ""

        lines = ["Available outputs from previous runs:"]
        total = 0
        for name, path in self.known_paths.items():
            line = "- {}: {}".format(name, path)
            total += len(line)
            if total > max_chars:
                break
            lines.append(line)

        return "\n".join(lines)

    def context_for_router(self) -> str:
        """One-liner for router — ~10 tokens max."""
        if not self.tool_history:
            return ""
        completed = list(
            dict.fromkeys(t.tool_name for t in self.tool_history if t.status == "completed")
        )
        if not completed:
            return ""
        return "Already run: {}".format(", ".join(completed))

    def recent_messages(self, n: int = 5) -> List[Dict[str, str]]:
        """Last N messages only. Default 5 to stay lean."""
        return self.messages[-n:]

    # --- Persistence ---

    def save(self, base_dir: Path):
        """Save session to disk."""
        session_dir = base_dir / self.session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        path = session_dir / "session.json"
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, base_dir: Path, session_id: str) -> Optional["SessionMemory"]:
        """Load session from disk. Returns None if not found."""
        path = base_dir / session_id / "session.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            return cls(**data)
        except Exception as e:
            logger.error("Failed to load session %s: %s", session_id, e)
            return None

    @classmethod
    def get_or_create(cls, base_dir: Path, session_id: Optional[str] = None) -> "SessionMemory":
        """Load existing session or create new one."""
        if session_id:
            existing = cls.load(base_dir, session_id)
            if existing:
                return existing

        import uuid

        new_id = session_id or str(uuid.uuid4())[:8]
        workspace_dir = str(base_dir / new_id / "workspace")
        Path(workspace_dir).mkdir(parents=True, exist_ok=True)

        return cls(
            session_id=new_id,
            created_at=datetime.now().isoformat(),
            workspace_dir=workspace_dir,
        )
