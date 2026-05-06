"""FastAPI application entry point."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import chat_router, cohorts_router, pipelines_router, tools_router, viewer_router
from .config import settings
from .registry import ToolRegistry

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Tools Orchestration",
        description="Plugin-based multi-agent tool orchestration for computational pathology",
        version="0.1.0",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize registry on startup
    @app.on_event("startup")
    async def startup():
        logger.info("Loading tool registry from %s", settings.tools_dir)
        app.state.registry = ToolRegistry(settings.tools_dir)
        logger.info("Ready — %d tools loaded", len(app.state.registry))
        settings.workspaces_dir.mkdir(parents=True, exist_ok=True)

    # Include routers
    app.include_router(chat_router)
    app.include_router(tools_router)
    app.include_router(cohorts_router)
    app.include_router(pipelines_router)
    app.include_router(viewer_router)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "tools_loaded": len(app.state.registry) if hasattr(app.state, "registry") else 0,
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
