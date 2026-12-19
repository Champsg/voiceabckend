"""Health check and server restart endpoints."""

from __future__ import annotations

import asyncio
import gc
import os
import time

from fastapi import APIRouter, Depends, Request

from models.schemas import HealthResponse
from utils.security import api_key_auth


router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    engine = request.app.state.engine
    manager = request.app.state.manager
    return HealthResponse(
        status="ok",
        version=request.app.state.settings.version,
        model=engine.describe(),
        activeSessions=len(manager._sessions),  # noqa: SLF001 - app-internal
        uptimeSeconds=round(time.time() - request.app.state.started_at, 1),
    )


@router.post("/server/restart", dependencies=[Depends(api_key_auth)])
async def restart_server(request: Request) -> dict:
    """Reset active sessions and, under a supervisor loop, restart the process."""
    cleared = request.app.state.manager.reset_all()
    request.app.state.started_at = time.time()
    gc.collect()
    if os.getenv("ALLOW_PROCESS_RESTART") == "1":
        # Exit after the HTTP response flushes so run_backend.bat restarts uvicorn.
        asyncio.get_running_loop().call_later(0.15, os._exit, 75)
        return {"restarted": True, "mode": "process", "clearedSessions": cleared}
    return {"restarted": True, "mode": "soft", "clearedSessions": cleared}
