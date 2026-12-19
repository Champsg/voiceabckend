"""TTS chunk metadata and audio endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from models.schemas import ChunkMetadataResponse, WordTiming
from streaming.queue import GenerationManager
from utils.security import api_key_auth


router = APIRouter(prefix="/tts", tags=["tts"])


def _manager(request: Request) -> GenerationManager:
    return request.app.state.manager


def _lookup_chunk(request: Request, chunk_id: str):
    manager = _manager(request)
    # chunk_id format: {session_id}_{sequence:05d}
    if "_" not in chunk_id:
        raise HTTPException(status_code=404, detail="Chunk not found")
    session_id = chunk_id.rsplit("_", 1)[0]
    chunk = manager.get_chunk(session_id, chunk_id)
    if chunk is None:
        raise HTTPException(status_code=404, detail="Chunk not found")
    return chunk


@router.get(
    "/chunk/{chunk_id}",
    response_model=ChunkMetadataResponse,
    dependencies=[Depends(api_key_auth)],
)
async def chunk_metadata(chunk_id: str, request: Request) -> ChunkMetadataResponse:
    chunk = _lookup_chunk(request, chunk_id)
    session_id = chunk_id.rsplit("_", 1)[0]
    _manager(request).update_position(session_id, chunk.sequence)
    if chunk.status == "error":
        raise HTTPException(
            status_code=409,
            detail=chunk.error or "Chunk generation failed",
        )
    return ChunkMetadataResponse(
        chunkId=chunk.chunk_id,
        sessionId=session_id,
        sequence=chunk.sequence,
        status=chunk.status,
        text=chunk.text if chunk.status == "ready" else None,
        textStart=chunk.text_start,
        textEnd=chunk.text_end,
        wordStartIndex=chunk.word_start_index,
        duration=chunk.duration,
        words=(
            [
                WordTiming(
                    word=t.word,
                    start=t.start,
                    end=t.end,
                    index=chunk.word_start_index + t.index,
                    originalStart=t.original_start,
                    originalEnd=t.original_end,
                )
                for t in chunk.timings
            ]
            if chunk.status == "ready"
            else None
        ),
        audioUrl=(
            f"{request.app.state.settings.base_url}/tts/chunk/{chunk.chunk_id}/audio"
            if chunk.status == "ready" and chunk.audio_path
            else None
        ),
        error=chunk.error,
    )


@router.get(
    "/chunk/{chunk_id}/audio",
    dependencies=[Depends(api_key_auth)],
)
async def chunk_audio(chunk_id: str, request: Request) -> FileResponse:
    chunk = _lookup_chunk(request, chunk_id)
    session_id = chunk_id.rsplit("_", 1)[0]
    _manager(request).update_position(session_id, chunk.sequence)
    if chunk.status != "ready" or not chunk.audio_path:
        raise HTTPException(
            status_code=202,
            detail="Audio is not ready yet",
            headers={"Retry-After": "1"},
        )
    return FileResponse(
        chunk.audio_path,
        media_type="audio/wav",
        filename=f"{chunk.chunk_id}.wav",
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/chunk/{chunk_id}/retry",
    dependencies=[Depends(api_key_auth)],
)
async def retry_chunk(chunk_id: str, request: Request) -> dict:
    """Reset a failed chunk so the session worker retries it."""
    chunk = _lookup_chunk(request, chunk_id)
    if chunk.status != "error":
        return {"chunkId": chunk_id, "status": chunk.status, "queued": False}
    chunk.status = "pending"
    chunk.error = None
    chunk.attempts = 0
    return {"chunkId": chunk_id, "status": "pending", "queued": True}
