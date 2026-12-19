"""Session lifecycle endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from models.schemas import (
    CancelResponse,
    ChunkListResponse,
    ChunkSummary,
    CreateSessionRequest,
    CreateSessionResponse,
    PruneResponse,
    SessionStatusResponse,
)
from streaming.queue import GenerationManager
from tts.chunker import chunk_text
from utils.security import api_key_auth
from utils.text import validate_english


router = APIRouter(tags=["sessions"])


def _manager(request: Request) -> GenerationManager:
    return request.app.state.manager


@router.post(
    "/session",
    response_model=CreateSessionResponse,
    status_code=201,
    dependencies=[Depends(api_key_auth)],
)
async def create_session(
    body: CreateSessionRequest,
    request: Request,
) -> CreateSessionResponse:
    settings = request.app.state.settings
    manager = _manager(request)

    if len(body.text) > settings.request_max_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Text exceeds the maximum supported size "
            f"({settings.request_max_chars} characters).",
        )
    error = validate_english(body.text, strict=settings.strict_english)
    if error:
        raise HTTPException(status_code=422, detail=error)

    chunks, total_words = chunk_text(
        body.text,
        chunk_max_chars=settings.chunk_max_chars,
        first_chunk_max_chars=settings.first_chunk_max_chars,
        chunk_max_words=settings.chunk_max_words,
    )
    if not chunks:
        raise HTTPException(status_code=422, detail="No readable text found.")

    session_id = uuid.uuid4().hex
    voice = body.voice or settings.kokoro_voice
    try:
        state = manager.create_session(
            session_id=session_id,
            text=body.text,
            voice=voice,
            chunks=chunks,
            start_at_word=body.start_at_word,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Return all chunk summaries so clients have full metadata for the entire document
    page = [c.to_summary() for c in state.chunks]
    return CreateSessionResponse(
        sessionId=session_id,
        voice=voice,
        status=state.status,
        totalWords=total_words,
        totalChars=len(body.text),
        chunkCount=len(state.chunks),
        nextOffset=0,
        chunks=[ChunkSummary(**item) for item in page],
    )


@router.get(
    "/session/{session_id}",
    response_model=SessionStatusResponse,
    dependencies=[Depends(api_key_auth)],
)
async def session_status(session_id: str, request: Request) -> SessionStatusResponse:
    state = _manager(request).get_session(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionStatusResponse(
        sessionId=state.session_id,
        status=state.status,
        voice=state.voice,
        totalWords=state.total_words,
        totalChars=len(state.text),
        chunkCount=len(state.chunks),
        counts=state.counts(),
        positionSequence=state.position_sequence,
        expiresAt=state.expires_at,
    )


@router.get(
    "/session/{session_id}/chunks",
    response_model=ChunkListResponse,
    dependencies=[Depends(api_key_auth)],
)
async def list_chunks(
    session_id: str,
    request: Request,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=5000),
) -> ChunkListResponse:
    state = _manager(request).get_session(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")
    page = [c.to_summary() for c in state.chunks[offset : offset + limit]]
    next_offset = offset + len(page) if offset + len(page) < len(state.chunks) else None
    return ChunkListResponse(
        sessionId=session_id,
        offset=offset,
        limit=limit,
        total=len(state.chunks),
        nextOffset=next_offset,
        chunks=[ChunkSummary(**item) for item in page],
    )


@router.post(
    "/session/{session_id}/cancel",
    response_model=CancelResponse,
    dependencies=[Depends(api_key_auth)],
)
async def cancel_session(session_id: str, request: Request) -> CancelResponse:
    manager = _manager(request)
    if manager.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    await manager.cancel_session(session_id)
    return CancelResponse(sessionId=session_id, cancelled=True)


@router.delete(
    "/session/{session_id}/audio",
    response_model=PruneResponse,
    dependencies=[Depends(api_key_auth)],
)
async def prune_audio(
    session_id: str,
    request: Request,
    before: int = Query(default=0, ge=0),
) -> PruneResponse:
    """Delete cached audio for chunks before ``before`` to free memory."""
    manager = _manager(request)
    if manager.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    removed = manager.prune_audio(session_id, before)
    return PruneResponse(sessionId=session_id, removed=removed)


@router.delete(
    "/session/{session_id}",
    dependencies=[Depends(api_key_auth)],
    status_code=204,
)
async def delete_session(session_id: str, request: Request) -> None:
    manager = _manager(request)
    if not manager.destroy_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
