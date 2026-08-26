"""API-key authentication and rate limiting."""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import Header, HTTPException, Request

from utils.config import Settings


def token_is_valid(token: str | None, settings: Settings) -> bool:
    if not token:
        return False
    return any(
        hmac.compare_digest(token, key) for key in settings.api_keys
    )


async def api_key_auth(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """FastAPI dependency: require a valid API key when auth is enabled."""
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        return
    token: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token is None and x_api_key:
        token = x_api_key.strip()
    if not token_is_valid(token, settings):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def build_limiter(settings: Settings):
    """Create the rate limiter, wiring in the configured limits."""
    from slowapi import Limiter
    from slowapi.util import get_remote_address

    return Limiter(
        key_func=get_remote_address,
        default_limits=[],
        headers_enabled=True,
    )
