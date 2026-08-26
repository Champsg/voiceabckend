"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


def _csv(value: str | None, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if value is None or not value.strip():
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass
class Settings:
    """Server settings. Every field can be overridden through the environment."""

    # --- general ---
    app_name: str = "Speechify-Style TTS Reader"
    version: str = "1.0.0"
    debug: bool = field(default_factory=lambda: _bool(os.getenv("DEBUG"), False))
    base_url: str = field(
        default_factory=lambda: os.getenv("BASE_URL", "http://localhost:8000")
    )
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _int(os.getenv("PORT"), 8000))

    # --- security / abuse protection ---
    api_keys: tuple[str, ...] = field(
        default_factory=lambda: _csv(os.getenv("API_KEYS"))
    )
    auth_enabled: bool = field(
        default_factory=lambda: _bool(os.getenv("AUTH_ENABLED"), False)
    )
    request_max_chars: int = field(
        default_factory=lambda: _int(os.getenv("REQUEST_MAX_CHARS"), 2_000_000)
    )
    strict_english: bool = field(
        default_factory=lambda: _bool(os.getenv("STRICT_ENGLISH"), True)
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _csv(os.getenv("CORS_ORIGINS"), ("*",))
    )
    rate_limit_sessions: str = field(
        default_factory=lambda: os.getenv("RATE_LIMIT_SESSIONS", "10/minute")
    )
    rate_limit_chunks: str = field(
        default_factory=lambda: os.getenv("RATE_LIMIT_CHUNKS", "300/minute")
    )

    # --- Kokoro TTS ---
    kokoro_repo_id: str = field(
        default_factory=lambda: os.getenv("KOKORO_REPO_ID", "hexgrad/Kokoro-82M")
    )
    kokoro_voice: str = field(
        default_factory=lambda: os.getenv("KOKORO_VOICE", "af_bella")
    )
    # "cuda", "cpu", or None for automatic detection
    kokoro_device: str | None = field(
        default_factory=lambda: os.getenv("KOKORO_DEVICE") or None
    )
    kokoro_preload: bool = field(
        default_factory=lambda: _bool(os.getenv("KOKORO_PRELOAD"), True)
    )
    kokoro_sample_rate: int = field(
        default_factory=lambda: _int(os.getenv("KOKORO_SAMPLE_RATE"), 24000)
    )

    # --- text chunking ---
    chunk_max_chars: int = field(
        default_factory=lambda: _int(os.getenv("CHUNK_MAX_CHARS"), 340)
    )
    first_chunk_max_chars: int = field(
        default_factory=lambda: _int(os.getenv("FIRST_CHUNK_MAX_CHARS"), 240)
    )
    chunk_max_words: int = field(
        default_factory=lambda: _int(os.getenv("CHUNK_MAX_WORDS"), 55)
    )

    # --- generation queue ---
    prefetch_chunks: int = field(
        default_factory=lambda: _int(os.getenv("PREFETCH_CHUNKS"), 4)
    )
    max_concurrent_generations: int = field(
        default_factory=lambda: _int(os.getenv("MAX_CONCURRENT_GENERATIONS"), 2)
    )
    generation_retries: int = field(
        default_factory=lambda: _int(os.getenv("GENERATION_RETRIES"), 3)
    )
    session_ttl_seconds: int = field(
        default_factory=lambda: _int(os.getenv("SESSION_TTL_SECONDS"), 3600)
    )
    audio_dir: str = field(
        default_factory=lambda: os.getenv("AUDIO_DIR", "./data/audio")
    )
    max_sessions: int = field(
        default_factory=lambda: _int(os.getenv("MAX_SESSIONS"), 64)
    )
