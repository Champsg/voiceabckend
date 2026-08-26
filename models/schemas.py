"""API request and response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2_000_000,
        description="English text to read. Very large documents are supported.",
    )
    voice: str | None = Field(
        default=None,
        description="Kokoro voice name (e.g. af_bella, am_michael). Defaults to server voice.",
    )
    start_at_word: int = Field(
        default=0,
        ge=0,
        description="Global word index to begin reading from (0 = start).",
    )


class ChunkSummary(BaseModel):
    chunkId: str
    sequence: int
    textStart: int
    textEnd: int
    wordStartIndex: int
    wordCount: int
    status: str


class CreateSessionResponse(BaseModel):
    sessionId: str
    voice: str
    status: str
    totalWords: int
    totalChars: int
    chunkCount: int
    nextOffset: int = 0
    chunks: list[ChunkSummary]


class WordTiming(BaseModel):
    word: str
    start: float
    end: float
    index: int
    originalStart: int
    originalEnd: int


class ChunkMetadataResponse(BaseModel):
    chunkId: str
    sessionId: str
    sequence: int
    status: str
    text: str | None = None
    textStart: int
    textEnd: int
    wordStartIndex: int
    duration: float | None = None
    words: list[WordTiming] | None = None
    audioUrl: str | None = None
    error: str | None = None


class ChunkListResponse(BaseModel):
    sessionId: str
    offset: int
    limit: int
    total: int
    nextOffset: int | None
    chunks: list[ChunkSummary]


class SessionStatusResponse(BaseModel):
    sessionId: str
    status: str
    voice: str
    totalWords: int
    totalChars: int
    chunkCount: int
    counts: dict
    positionSequence: int
    expiresAt: float


class CancelResponse(BaseModel):
    sessionId: str
    cancelled: bool


class PruneResponse(BaseModel):
    sessionId: str
    removed: int


class HealthResponse(BaseModel):
    status: str
    version: str
    model: dict
    activeSessions: int
    uptimeSeconds: float


class ErrorResponse(BaseModel):
    detail: str
