"""Session workspace management for tool I/O."""

from __future__ import annotations

import uuid
from pathlib import Path


class Workspace:
    """Isolated filesystem namespace for a session. All tools read/write here."""

    def __init__(self, base_dir: Path, session_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.root = base_dir / self.session_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.input_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    def tool_output_dir(self, tool_name: str) -> Path:
        """Get or create output directory for a specific tool."""
        d = self.output_dir / tool_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def validate_path(self, path: str) -> Path:
        """Validate that a path is within the workspace (prevent traversal)."""
        resolved = Path(path).resolve()
        workspace_resolved = self.root.resolve()
        if not str(resolved).startswith(str(workspace_resolved)):
            raise ValueError(f"Path traversal detected: {path} is outside workspace")
        return resolved
