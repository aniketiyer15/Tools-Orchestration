"""Centralized error taxonomy and recovery strategies."""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional, List
from pydantic import BaseModel


class ErrorCategory(str, Enum):
    ENVIRONMENT = "environment"
    INPUT = "input"
    RUNTIME = "runtime"
    DEPENDENCY = "dependency"
    LLM = "llm"
    PERMISSION = "permission"
    NETWORK = "network"
    UNKNOWN = "unknown"


class RecoveryAction(str, Enum):
    AUTO_FIX = "auto_fix"
    SUGGEST = "suggest"
    RETRY = "retry"
    SKIP = "skip"
    ABORT = "abort"


class ToolError(BaseModel):
    category: ErrorCategory
    tool_name: str
    step_name: str = ""
    message: str
    stderr_snippet: str = ""
    diagnosis: str = ""
    recovery_actions: List[RecoveryAction] = []
    fix_commands: List[str] = []
    auto_fixed: bool = False
    auto_fix_detail: str = ""


ERROR_PATTERNS = [
    # libvips C-library missing — must come BEFORE the generic ModuleNotFoundError
    # rule because the pyvips traceback also contains "No module named '_libvips'"
    # (a private fallback module) and we don't want auto-fix to "pip install _libvips".
    (["libvips.so", "cannot load library 'libvips"],
     ErrorCategory.ENVIRONMENT,
     "libvips C library is not installed. Install the bundled wheel.",
     ["uv pip install pyvips-binary"],
     [RecoveryAction.SUGGEST]),
    (["ModuleNotFoundError", "No module named"],
     ErrorCategory.ENVIRONMENT,
     "Required Python package not installed.",
     [],
     [RecoveryAction.AUTO_FIX, RecoveryAction.SUGGEST]),
    (["CUDA out of memory", "OutOfMemoryError"],
     ErrorCategory.RUNTIME,
     "GPU out of memory. Will retry with smaller batch or CPU.",
     [],
     [RecoveryAction.AUTO_FIX, RecoveryAction.RETRY]),
    (["CUDA is not available", "Torch not compiled with CUDA"],
     ErrorCategory.RUNTIME,
     "No GPU available. Will retry on CPU.",
     [],
     [RecoveryAction.AUTO_FIX, RecoveryAction.RETRY]),
    (["FileNotFoundError", "No such file or directory"],
     ErrorCategory.INPUT,
     "Input file or directory not found.",
     [],
     [RecoveryAction.SUGGEST]),
    (["No images found", "No files found", "0 slides"],
     ErrorCategory.INPUT,
     "Input directory is empty or has no processable files.",
     [],
     [RecoveryAction.SUGGEST]),
    (["Permission denied", "PermissionError"],
     ErrorCategory.PERMISSION,
     "Insufficient file permissions.",
     [],
     [RecoveryAction.SUGGEST]),
    (["No space left", "Disk quota exceeded"],
     ErrorCategory.PERMISSION,
     "Disk full or quota exceeded.",
     ["Cluster-quota", "du -sh ~/*"],
     [RecoveryAction.SUGGEST, RecoveryAction.ABORT]),
    (["HfHubHTTPError", "401 Client Error"],
     ErrorCategory.NETWORK,
     "HuggingFace auth failed. Set HF_TOKEN.",
     ["export HF_TOKEN=<your_token>"],
     [RecoveryAction.SUGGEST]),
    (["AuthenticationError", "API key", "Incorrect API key", "provide an API key"],
     ErrorCategory.LLM,
     "API key missing or invalid. Set it in backend/.env",
     ["Edit backend/.env and set OPENAI_API_KEY=sk-..."],
     [RecoveryAction.SUGGEST, RecoveryAction.ABORT]),
    (["RateLimitError", "Rate limit"],
     ErrorCategory.LLM,
     "API rate limit reached. Will retry after delay.",
     [],
     [RecoveryAction.RETRY]),
    (["ConnectionError", "Connection refused", "timeout"],
     ErrorCategory.NETWORK,
     "Network connection failed.",
     [],
     [RecoveryAction.RETRY, RecoveryAction.SUGGEST]),
]


def classify_error(
    stderr: str, stdout: str, tool_name: str,
    step_name: str = "", returncode: int = 1,
) -> ToolError:
    """Classify an error from tool output and return structured diagnosis."""
    combined = (stderr + "\n" + stdout).lower()

    for patterns, category, diagnosis, fix_cmds, recovery in ERROR_PATTERNS:
        for p in patterns:
            if p.lower() in combined:
                actual_fix_cmds = list(fix_cmds)
                actual_diagnosis = diagnosis

                # Module-name extraction is specific to the ModuleNotFoundError
                # pattern. Other patterns (e.g. libvips) may also have "no module
                # named" elsewhere in stderr but provide their own diagnosis.
                is_module_pattern = "ModuleNotFoundError" in patterns
                if is_module_pattern and "no module named" in combined:
                    module = _extract_module(stderr + stdout)
                    if module:
                        # Skip private/internal CPython extension modules — they
                        # are not installable via pip and almost always indicate
                        # a missing system library (e.g. _libvips, _ssl).
                        if module.startswith("_"):
                            actual_fix_cmds = []
                            actual_diagnosis = (
                                "Missing internal module '{}'. This usually means a "
                                "system library (not a pip package) is missing — check "
                                "the full traceback for the underlying OSError."
                            ).format(module)
                            recovery = [RecoveryAction.SUGGEST]
                        else:
                            actual_fix_cmds = ["pip install " + module]
                            actual_diagnosis = "Package '{}' is not installed.".format(module)

                return ToolError(
                    category=category,
                    tool_name=tool_name,
                    step_name=step_name,
                    message=_last_error_line(stderr),
                    stderr_snippet=stderr[-500:] if stderr else "",
                    diagnosis=actual_diagnosis,
                    recovery_actions=recovery,
                    fix_commands=actual_fix_cmds,
                )

    return ToolError(
        category=ErrorCategory.UNKNOWN,
        tool_name=tool_name,
        step_name=step_name,
        message=_last_error_line(stderr) or "Exit code {}".format(returncode),
        stderr_snippet=stderr[-500:] if stderr else "",
        diagnosis="Unexpected error. Check stderr for details.",
        recovery_actions=[RecoveryAction.SUGGEST],
    )


def _extract_module(text: str) -> Optional[str]:
    m = re.search(r"No module named ['\"]?(\w[\w.]*)['\"]?", text)
    return m.group(1).split(".")[0] if m else None


def _last_error_line(stderr: str) -> str:
    if not stderr:
        return ""
    for line in reversed(stderr.strip().split("\n")):
        line = line.strip()
        if line and ("Error" in line or "Exception" in line):
            return line
    lines = [l.strip() for l in stderr.strip().split("\n") if l.strip()]
    return lines[-1] if lines else ""
