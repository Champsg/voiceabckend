"""Speechify-style TTS reader backend.

FastAPI application that hosts Kokoro-82M, chunks large documents, generates
audio asynchronously, streams progress over WebSockets and exposes chunk
metadata (including word-level timestamps) over HTTP.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api import health, sessions, tts, ws
from streaming.events import EventBus
from streaming.queue import GenerationManager
from tts.model import KokoroEngine
from utils.config import Settings
from utils.security import build_limiter


load_dotenv()

logging.basicConfig(
    level=logging.DEBUG if Settings().debug else logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = app.state.settings
    app.state.started_at = time.time()
    Path(settings.audio_dir).mkdir(parents=True, exist_ok=True)
    if settings.kokoro_preload:
        logger.info("Preloading Kokoro model (%s, voice=%s)...", settings.kokoro_repo_id, settings.kokoro_voice)
        await asyncio.to_thread(app.state.engine.load)
        logger.info("Kokoro model loaded: %s", app.state.engine.describe())

    janitor = asyncio.create_task(_janitor_loop(app))
    yield
    janitor.cancel()
    await app.state.manager.shutdown()


async def _janitor_loop(app: FastAPI) -> None:
    while True:
        await asyncio.sleep(30)
        await app.state.manager.expire_old_sessions()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    engine = KokoroEngine(settings)
    bus = EventBus()
    manager = GenerationManager(engine, settings, bus)
    limiter = build_limiter(settings)

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs" if settings.debug else "/docs",
        redoc_url=None if settings.debug else "/redoc",
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.event_bus = bus
    app.state.manager = manager
    app.state.limiter = limiter
    app.state.started_at = time.time()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=settings.cors_origins != ("*",),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @app.middleware("http")
    async def request_size_limit(request: Request, call_next):
        if request.url.path == "/session" and request.method == "POST":
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > settings.request_max_chars * 4:
                from fastapi.responses import JSONResponse

                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request body too large"},
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.include_router(health.router)
    app.include_router(sessions.router)
    app.include_router(tts.router)
    app.include_router(ws.router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = app.state.settings
    uvicorn.run(
        "app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
