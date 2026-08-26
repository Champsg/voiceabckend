"""WebSocket endpoint for streaming session events."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect

from streaming.events import EventBus
from streaming.queue import GenerationManager
from utils.security import token_is_valid


logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


@router.websocket("/ws/{session_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
    token: str | None = Query(default=None),
):
    app = websocket.app
    settings = app.state.settings
    manager: GenerationManager = app.state.manager
    bus: EventBus = app.state.event_bus

    if settings.auth_enabled:
        if not token_is_valid(token, settings):
            await websocket.close(code=4401, reason="Missing or invalid API key")
            return

    state = manager.get_session(session_id)
    if state is None:
        await websocket.close(code=4404, reason="Session not found")
        return

    await websocket.accept()
    queue = bus.subscribe(session_id)
    send_task = asyncio.create_task(_forward(queue, websocket))
    try:
        await websocket.send_json(
            {
                "type": "session_state",
                "sessionId": session_id,
                "status": state.status,
                "counts": state.counts(),
                "positionSequence": state.position_sequence,
            }
        )
        while True:
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue
            mtype = message.get("type")
            if mtype == "prefetch":
                count = int(message.get("count", 4))
                manager.update_prefetch(session_id, count)
                await websocket.send_json({"type": "ack", "prefetch": count})
            elif mtype == "jump":
                sequence = int(message.get("sequence", 0))
                manager.update_position(session_id, sequence)
                await websocket.send_json(
                    {"type": "ack", "jump": sequence}
                )
            elif mtype == "advance":
                # Same semantics as jump: slide the generation window forward
                # as playback progresses.
                sequence = int(message.get("sequence", 0))
                manager.update_position(session_id, sequence)
                await websocket.send_json(
                    {"type": "ack", "advance": sequence}
                )
            elif mtype == "ping":
                await websocket.send_json(
                    {"type": "pong", "t": message.get("t")}
                )
            elif mtype == "retry":
                chunk = manager.get_chunk(session_id, str(message.get("chunkId", "")))
                if chunk and chunk.status == "error":
                    chunk.status = "pending"
                    chunk.error = None
                    chunk.attempts = 0
                    await websocket.send_json(
                        {"type": "ack", "retry": chunk.chunk_id}
                    )
    except WebSocketDisconnect:
        pass
    finally:
        send_task.cancel()
        bus.unsubscribe(session_id, queue)


async def _forward(queue: asyncio.Queue, websocket: WebSocket) -> None:
    try:
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except asyncio.CancelledError:
        pass
    except Exception:  # noqa: BLE001 - connection already gone
        pass
