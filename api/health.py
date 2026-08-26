"""Health check endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from models.schemas import HealthResponse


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
