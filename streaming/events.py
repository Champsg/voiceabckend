"""In-process event bus for WebSocket subscribers."""

from __future__ import annotations

import asyncio
import logging


logger = logging.getLogger(__name__)


class EventBus:
    """Broadcasts session events to all connected WebSocket clients."""

    def __init__(self, max_queue: int = 200):
        self._subscribers: dict[str, set[asyncio.Queue]] = {}
        self._max_queue = max_queue

    def subscribe(self, session_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._max_queue)
        self._subscribers.setdefault(session_id, set()).add(queue)
        return queue

    def unsubscribe(self, session_id: str, queue: asyncio.Queue) -> None:
        subscribers = self._subscribers.get(session_id)
        if subscribers is None:
            return
        subscribers.discard(queue)
        if not subscribers:
            self._subscribers.pop(session_id, None)

    async def publish(self, session_id: str, event: dict) -> None:
        subscribers = list(self._subscribers.get(session_id, ()))
        if not subscribers:
            return
        for queue in subscribers:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # Drop the oldest event so latency-critical events get through.
                try:
                    queue.get_nowait()
                    queue.put_nowait(event)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass
