"""Application configuration via environment variables."""

import os
from typing import List
from pathlib import Path
from pydantic_settings import BaseSettings

# Load all .env vars into os.environ so subprocesses (tool executors) inherit them.
# pydantic-settings only reads its own fields; this ensures HF_TOKEN etc. propagate.
_env_file = Path(__file__).resolve().parent.parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            _k, _v = _k.strip(), _v.strip()
            if _k and _k not in os.environ:
                os.environ[_k] = _v


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    router_model: str = "gpt-4o-mini"
    planner_model: str = "gpt-4o"
    summary_model: str = "gpt-4o-mini"

    # Paths
    tools_dir: Path = Path(__file__).resolve().parent.parent.parent / "tools"
    agents_dir: Path = Path(__file__).resolve().parent.parent.parent / "agents"
    workspaces_dir: Path = Path(__file__).resolve().parent.parent.parent / "workspaces"

    # Cohorts
    cohort_directories: str = ""  # comma-separated "name:/path,name2:/path2"

    # Server
    host: str = "0.0.0.0"
    port: int = 8001
    log_level: str = "INFO"
    cors_origins: List[str] = ["http://localhost:3000"]

    # Execution
    default_executor: str = "local"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
